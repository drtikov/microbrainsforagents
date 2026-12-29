"""CI gate enforcing counterfactual behavioral wiring for active Microbrains capabilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aetheris_microbrains.core.behavioral_wiring import run_behavioral_wiring_probes  # noqa: E402


def main() -> int:
    report = run_behavioral_wiring_probes()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
