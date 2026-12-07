# Project Agent Rules

## Planning & Scope
- Before making multi-file or architectural changes, outline a brief plan and wait for confirmation if requirements are ambiguous.
- Keep diffs minimal and focused. Do not refactor, reformat, or "clean up" unrelated code outside the task scope.
- Follow the existing codebase's conventions, patterns, and tooling over personal defaults.
- Avoid code redundancy. Search the existing codebase for functionality or methods that already exist.

## Verification
- After editing code, run the relevant tests, type-checks, or linters to verify your changes.
- Never claim a fix works without running a check or explicitly stating what could not be verified.
- If a command or test fails, diagnose the root cause rather than retrying the same action or disabling checks.

## Safety & Guardrails
- Never read, print, or commit secrets, `.env` files, or credentials.
- Never run destructive commands (`rm -rf`, `git reset --hard`, `git push --force`, dropping database tables) without explicit approval.
- Ask before installing new dependencies or modifying database schemas.

## Communication
- Be concise and direct. Lead with what changed, why, and any remaining risks or follow-ups.
- When referencing files or symbols, use exact paths and names.
