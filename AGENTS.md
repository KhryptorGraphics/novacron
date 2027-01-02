# Agent Instructions

This project uses **bd** (beads) for issue tracking. Run `bd onboard` to get started.

## Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --status in_progress  # Claim work
bd close <id>         # Complete work
bd sync               # Sync with git
```

## Landing the Plane (Session Completion)

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   bd sync
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds

## Phase 10 Additions (2026-12)

Self-contained quick reference for the directories, environment variables and gates that the
finish-plan (phases 1-10) introduced. The narrative and dated record live in `STATUS.md`;
shipped route truth is `docs/CANONICAL_CONTRACT_MATRIX.md`.

### New directories

| Path | Purpose |
|---|---|
| `frontend/src/app/marketplace/` | marketplace pages: browse, `offers/[id]`, `orders`, `sell`; admin at `frontend/src/app/admin/marketplace/` |
| `frontend/src/components/marketplace/` | `OfferCard`, `RatingStars`, `DeployDialog`, `OfferFormDialog`, `EarningsChart`, `LabeledSlider` |
| `backend/core/netutil/` | `peer.go` (`PeerScheme`/`PeerURL`/`PeerHTTPClient`), `execpath.go` (`FixedPath`), `clientip.go` |

### New environment variables

- Sandbox: `NOVACRON_PROCESS_SANDBOX` (`bwrap`, or unset/`none`).
- TLS: server `TLS_ENABLED`/`TLS_CERT_FILE`/`TLS_KEY_FILE`; peers `NOVACRON_PEER_SCHEME`, `NOVACRON_PEER_CA_FILE`.
- Billing: `NOVACRON_VCPU_METER_INTERVAL` (default 60s, floor 10s); `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET`, `STRIPE_API_BASE`.
- Marketplace: `NOVACRON_MARKETPLACE_TAKE_RATE` (default 0.12).
- Backups: `NOVACRON_BACKUP_PATH`.

### New gates

- Build-tag gate: `scripts/check-build-tags.sh` compiles the default build and the eight supported `novacron_*` variant tags; the two broken `novacron_vm_*` cohorts and their `scripts/build-tag-baseline.txt` pin were deleted on 2027-01-01, so any failing supported tag is a regression.
- Real-Postgres gate: every new api-server SQL statement gets a real-Postgres test (`openTestDB`) besides its sqlmock test.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **novacron** (137752 symbols, 245584 relationships, 682 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).
> On query/context/impact/cypher object results, read staleness.status and branch/lastCommit. Re-analyze only for behind or diverged — current is clone HEAD, not main.

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/novacron/context` | Codebase overview, check index freshness |
| `gitnexus://repo/novacron/clusters` | All functional areas |
| `gitnexus://repo/novacron/processes` | All execution flows |
| `gitnexus://repo/novacron/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
