---
name: microbrains
description: Pre-flight safety gate and economics toolkit for Grok Build. Use when installing/enabling Microbrains (Aetheris) hooks in `.cursor/hooks.json`, checking why a command or edit was blocked, running `aetheris install grok`, pre-flight checking a diff, or reading the decision journal. Triggers - "microbrains", "aetheris", "grok build", "pre-flight gate", "why was this blocked", "hooks.json", "decision journal".
---

# Aetheris Microbrains — Grok Build Pre-Flight Gate

Deterministic local safety gate (`<2 ms` in-process, or sub-millisecond with `aetheris-gate --auto-daemon`) across Grok Build's 8 hook events in `.cursor/hooks.json`:

- `preToolUse` (`Write|Edit|StrReplace|Delete|Read|Grep|Glob|WebFetch|WebSearch|EditNotebook|CallMcpTool|FetchMcpResource|Task`) — `ask` passes through on novel tools, hard denies exit `2`
- `postToolUse` (sync secret/injection scrub with `--replace-tool-output`)
- `beforeShellExecution` / `afterShellExecution`
- `beforeMCPExecution` / `afterMCPExecution`
- `beforeReadFile` (`.env` / credential read veto) / `afterFileEdit`

> Control-plane guard: `.cursor/hooks.json` and `.cursor/skills/` are write-protected by Layer 0 while active. Set `AETHERIS_ALLOW_POLICY_EDIT=1` for operator maintenance.

## Quick Setup & Commands

1. **Install the package** (if `python -c "import aetheris_microbrains"` fails):
   ```bash
   pip install -e .
   # or: pip install aetheris-microbrains
   ```

2. **Shadow mode first** (observe-only, never blocks while verifying):
   ```bash
   python .cursor/skills/microbrains/install_hook.py --shadow --preset solo-dev
   ```

3. **Enforce mode** (drop `--shadow` once verified; replaces any legacy `--host cursor` hook entry cleanly):
   ```bash
   python .cursor/skills/microbrains/install_hook.py --preset solo-dev
   # or via unified CLI:
   aetheris install grok --workspace .
   ```

   Useful flags: `--profile strict|dev|guardrails`, `--policy FILE`, `--user` (`~/.cursor/hooks.json`), `--workspace DIR`, `--dry-run`, `--self-test`, `--remove`, `--no-rust-shim`.

4. **Explain a deny / ask verdict** (fix the command instead of retrying the identical payload):
   ```bash
   python -m aetheris_microbrains.audit --explain
   python -m aetheris_microbrains.audit --tail 20
   ```

5. **Decision journal location:**
   - Windows: `%LOCALAPPDATA%\aetheris-microbrains\decision_journal.jsonl`
   - Linux / macOS: `~/.local/state/aetheris-microbrains/decision_journal.jsonl` (or `$XDG_STATE_HOME`)
