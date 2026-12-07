use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::chunk::{validate_chunk_readers, ChunkReader};
use crate::kmer::validate_k;
use crate::query::{
    query_aggregate_with_readers, query_profile_with_readers, ActiveLibrary, AggregateOutput,
    ProfilePoint, QueryLocus, QueryOptions,
};
use crate::{NascaError, Result};

/// Execution lane selecting which isolated Rayon thread pool runs a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryLane {
    Interactive,
    Batch,
}

/// Expected identity of an active `.nsc` chunk from `catalog.sqlite`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSpec {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub checksum_xxh64: u64,
}

/// Summary returned by [`QueryEngine::reload_chunks`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReloadStats {
    pub chunks_loaded: usize,
    pub chunks_reused: usize,
    pub chunks_opened: usize,
    pub chunks_removed: usize,
    pub generation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ChunkIdentity {
    path: PathBuf,
    file_bytes: u64,
    checksum_xxh64: u64,
}

#[derive(Default)]
struct ChunkSnapshot {
    generation: u64,
    by_identity: HashMap<ChunkIdentity, Arc<ChunkReader>>,
    readers: Vec<Arc<ChunkReader>>,
    loaded_library_ids: HashSet<u32>,
}

/// Persistent, lock-free-read query engine holding mmap'd `.nsc` chunks across requests with
/// isolated interactive and batch Rayon thread pools and zero-downtime chunk hot-reloading.
pub struct QueryEngine {
    k: u8,
    default_cache_blocks: usize,
    interactive_pool: ThreadPool,
    batch_pool: ThreadPool,
    reload_lock: Mutex<()>,
    snapshot: RwLock<Arc<ChunkSnapshot>>,
}

impl QueryEngine {
    /// Create an empty [`QueryEngine`] with dedicated interactive and batch Rayon pools.
    pub fn new(
        k: u8,
        interactive_threads: usize,
        batch_threads: usize,
        default_cache_blocks: usize,
    ) -> Result<Self> {
        validate_k(k)?;
        if interactive_threads == 0 {
            return Err(NascaError::InvalidInput(
                "interactive_threads must be >= 1".into(),
            ));
        }
        if batch_threads == 0 {
            return Err(NascaError::InvalidInput(
                "batch_threads must be >= 1".into(),
            ));
        }
        if default_cache_blocks == 0 {
            return Err(NascaError::InvalidInput(
                "default_cache_blocks must be >= 1".into(),
            ));
        }

        let interactive_pool = ThreadPoolBuilder::new()
            .num_threads(interactive_threads)
            .thread_name(|idx| format!("nasca-interactive-{idx}"))
            .build()
            .map_err(|e| {
                NascaError::InvalidInput(format!("failed to create interactive thread pool: {e}"))
            })?;
        let batch_pool = ThreadPoolBuilder::new()
            .num_threads(batch_threads)
            .thread_name(|idx| format!("nasca-batch-{idx}"))
            .build()
            .map_err(|e| {
                NascaError::InvalidInput(format!("failed to create batch thread pool: {e}"))
            })?;

        Ok(Self {
            k,
            default_cache_blocks,
            interactive_pool,
            batch_pool,
            reload_lock: Mutex::new(()),
            snapshot: RwLock::new(Arc::new(ChunkSnapshot::default())),
        })
    }

    pub fn k(&self) -> u8 {
        self.k
    }

    pub fn default_cache_blocks(&self) -> usize {
        self.default_cache_blocks
    }

    pub fn chunk_count(&self) -> usize {
        self.read_snapshot().readers.len()
    }

    pub fn generation(&self) -> u64 {
        self.read_snapshot().generation
    }

    /// Return true iff every `library_id` in `library_ids` is present in the currently loaded chunk snapshot.
    pub fn has_all_libraries(&self, library_ids: &[u32]) -> bool {
        let snap = self.read_snapshot();
        library_ids
            .iter()
            .all(|id| snap.loaded_library_ids.contains(id))
    }

    /// Return the sorted `library_id`s present across all currently loaded chunks.
    pub fn loaded_library_ids(&self) -> Vec<u32> {
        let snap = self.read_snapshot();
        let mut ids: Vec<u32> = snap.loaded_library_ids.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Incrementally reconcile the active chunk snapshot with `specs`, reusing unchanged open
    /// chunks and opening only newly added `.nsc` files before atomically swapping the snapshot.
    pub fn reload_chunks(&self, specs: &[ChunkSpec]) -> Result<ReloadStats> {
        let _guard = self
            .reload_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let current = self.read_snapshot();

        let mut seen_paths = HashSet::with_capacity(specs.len());
        let mut next_map = HashMap::with_capacity(specs.len());
        let mut next_readers = Vec::with_capacity(specs.len());
        let mut chunks_reused = 0usize;
        let mut chunks_opened = 0usize;

        for spec in specs {
            if !seen_paths.insert(spec.path.clone()) {
                return Err(NascaError::InvalidInput(format!(
                    "duplicate chunk path in reload specs: {}",
                    spec.path.display()
                )));
            }
            let ident = ChunkIdentity {
                path: spec.path.clone(),
                file_bytes: spec.file_bytes,
                checksum_xxh64: spec.checksum_xxh64,
            };
            if let Some(existing) = current.by_identity.get(&ident) {
                next_map.insert(ident, Arc::clone(existing));
                next_readers.push(Arc::clone(existing));
                chunks_reused += 1;
            } else {
                let reader = ChunkReader::open(&spec.path)?;
                if reader.file_bytes() != spec.file_bytes {
                    return Err(NascaError::Format(format!(
                        "chunk {} size mismatch: expected {}, actual {}",
                        spec.path.display(),
                        spec.file_bytes,
                        reader.file_bytes()
                    )));
                }
                if reader.checksum_xxh64() != spec.checksum_xxh64 {
                    return Err(NascaError::ChecksumMismatch {
                        expected: spec.checksum_xxh64,
                        actual: reader.checksum_xxh64(),
                    });
                }
                let arc = Arc::new(reader);
                next_map.insert(ident, Arc::clone(&arc));
                next_readers.push(arc);
                chunks_opened += 1;
            }
        }

        validate_chunk_readers(&next_readers, self.k)?;

        let mut loaded_library_ids = HashSet::new();
        for reader in &next_readers {
            loaded_library_ids.extend(reader.library_ids().iter().copied());
        }

        let chunks_removed = current.readers.len().saturating_sub(chunks_reused);
        let next_generation = current.generation.saturating_add(1);
        let chunks_loaded = next_readers.len();

        let next_snapshot = Arc::new(ChunkSnapshot {
            generation: next_generation,
            by_identity: next_map,
            readers: next_readers,
            loaded_library_ids,
        });

        // Swap under brief write lock and drop the old snapshot (and any unlinked mmaps) outside the lock.
        let _old_snapshot = {
            let mut slot = self
                .snapshot
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::replace(&mut *slot, next_snapshot)
        };
        drop(_old_snapshot);

        Ok(ReloadStats {
            chunks_loaded,
            chunks_reused,
            chunks_opened,
            chunks_removed,
            generation: next_generation,
        })
    }

    /// Run an aggregate query against the current chunk snapshot on the chosen execution lane.
    pub fn query_aggregate(
        &self,
        loci: &[QueryLocus],
        libraries: &[ActiveLibrary],
        opts: &QueryOptions,
        lane: QueryLane,
    ) -> Result<AggregateOutput> {
        if opts.k != self.k {
            return Err(NascaError::InvalidK(format!(
                "query k={} does not match engine k={}",
                opts.k, self.k
            )));
        }
        let effective_opts = self.effective_options(opts);
        let snap = self.read_snapshot();
        self.pool_for(lane).install(|| {
            query_aggregate_with_readers(&snap.readers, loci, libraries, &effective_opts)
        })
    }

    /// Run a 1-bp profile query against the current chunk snapshot on the chosen execution lane.
    pub fn query_profile(
        &self,
        loci: &[QueryLocus],
        libraries: &[ActiveLibrary],
        opts: &QueryOptions,
        lane: QueryLane,
    ) -> Result<Vec<ProfilePoint>> {
        if opts.k != self.k {
            return Err(NascaError::InvalidK(format!(
                "query k={} does not match engine k={}",
                opts.k, self.k
            )));
        }
        let effective_opts = self.effective_options(opts);
        let snap = self.read_snapshot();
        self.pool_for(lane).install(|| {
            query_profile_with_readers(&snap.readers, loci, libraries, &effective_opts)
        })
    }

    /// Apply `default_cache_blocks` when the caller passes `cache_blocks == 0`.
    fn effective_options(&self, opts: &QueryOptions) -> QueryOptions {
        let mut out = opts.clone();
        if out.cache_blocks == 0 {
            out.cache_blocks = self.default_cache_blocks;
        }
        out
    }

    fn pool_for(&self, lane: QueryLane) -> &ThreadPool {
        match lane {
            QueryLane::Interactive => &self.interactive_pool,
            QueryLane::Batch => &self.batch_pool,
        }
    }

    fn read_snapshot(&self) -> Arc<ChunkSnapshot> {
        let guard = self
            .snapshot
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(&guard)
    }
}
