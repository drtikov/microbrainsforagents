# Bandit `B608` (SQL Construction) Triage & Hardening Inventory (`v0.63.0`)

Every non-test SQL f-string and string concatenation site across `aetheris_microbrains/` (27 AST hits total, including 2 non-SQL prose messages in `core/repair_hints.py`) was audited on `main`.

## Remediations Applied

| File | Previous Pattern | Fix Applied |
| :--- | :--- | :--- |
| `autonomy/effect_coordinator.py` (`_ensure_column`) | Unchecked `f"PRAGMA table_info({table})"` / `ALTER TABLE {table} ADD COLUMN {column} {definition}` | Validated `table` & `column` via `validate_sqlite_identifier` against explicit `frozenset` allowlists (`_ALLOWED_MIGRATION_TABLES`, `_ALLOWED_MIGRATION_COLUMNS`) and rejected `;`, `--`, `/*` in `definition`. |
| `trials/registry.py` (line ~252) | `db.execute("DELETE FROM " + table)` in a loop | Replaced with explicit constant SQL statements (`DELETE FROM grouped`, `attempts`, `decisions`, `reservations`, `samples`, `plans`). |

## Audited False Positives (Safe by Construction)

| File(s) | Pattern | Why Safe |
| :--- | :--- | :--- |
| `autonomy/supervisor.py:48` | `SELECT * FROM {t} WHERE {k}=?` | `t` and `k` pass `validate_sqlite_identifier` with strict allowlists; value bound via `?`. |
| `autonomy/robot_evidence.py:164` | `CREATE TRIGGER ... track_order_{verb}` | `verb`/`source` drawn strictly from hardcoded tuple `("INSERT","NEW"), ("UPDATE","OLD"), ("DELETE","OLD")`. |
| `autonomy/campaigns.py:152,170` & `blackbox/index_recovery.py:60,156,165` | `SELECT`/`INSERT` with constant `FIELDS` | `FIELDS` is a module-level constant column list; all values bound via `?`. |
| `blackbox/store.py:222` | `SELECT COUNT(*) FROM {t}` | `t` passes `validate_sqlite_identifier` against `frozenset({"runs","events","evals","failures"})`. |
| `blackbox/budget.py:244`, `blackbox/failuredb/db.py:70,110` | Constant column-list projection | Static column lists only; all filter values bound via `?`. |
| `core/causal_effect_kernel.py:1505` | Parameterized `UPDATE cek_effects ...` | All values bound via `?`. |
| `core/shared_security_state.py:253,293` | `SELECT COUNT(*) FROM {tbl}` / `DELETE FROM {tbl}` | `tbl` validated against fixed internal table allowlist; bounds passed via `?`. |
| `recovery/receipts.py:367,441,454,459`, `recovery/readiness.py:70,91`, `recovery/study.py:105`, `r30_shadow.py:363` | `t_safe`/`c_safe` allowlisted + constant `where` clause | Table names validated via `validate_sqlite_identifier`; predicate strings are hardcoded constants; values bound via `?`. |
| `core/repair_hints.py:305,316` | Non-SQL prose strings matching `"update "` | Plain user-facing markdown text, not executed by SQLite. |

## Automated Guard
`aetheris_microbrains/tests/test_sql_b608_triage_and_holdout_ab_benchmark.py` verifies both runtime rejection of unsafe identifiers/DDL in `_ensure_column` and AST absence of unguarded `"DELETE FROM " + ...` patterns.
