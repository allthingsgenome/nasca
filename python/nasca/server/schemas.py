"""Pydantic v2 request schemas for the Nasca Query API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BedIntervalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chrom: str = Field(..., min_length=1)
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    name: str | None = None
    strand: str | None = None


class LocusMetaInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    locus_id: str = Field(..., min_length=1)
    chrom: str | None = None
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    strand: str | None = None
    seq_len: int | None = Field(default=None, ge=0)


class PreparedLociInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    encoding: Literal["zstd+base64"] = "zstd+base64"
    mask_softmasked: bool = False
    buffer_lengths: dict[str, int | None]
    data_b64: str
    locus_meta: list[LocusMetaInput]


class BaseQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Exactly one locus input mode:
    sequences: list[tuple[str, str]] | None = None
    genome: str | None = None
    bed_intervals: list[BedIntervalInput] | None = None
    bed_text: str | None = None
    use_mappability: bool | None = None
    prepared_loci: PreparedLociInput | None = None

    where: dict[str, Any] | None = None
    include_input: bool = True
    stranded: bool = False
    min_run_count: int = Field(default=1, ge=1)
    max_runs_fraction: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    max_kmer_cpm: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    mask_low_complexity: bool = False
    mask_softmasked: bool = False
    prefer_async: bool = False


class QueryRequest(BaseQueryRequest):
    pseudocount: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)
    format: Literal["json", "nasca-bin", "parquet"] = "json"


class ProfileRequest(BaseQueryRequest):
    format: Literal["json", "parquet"] = "json"
