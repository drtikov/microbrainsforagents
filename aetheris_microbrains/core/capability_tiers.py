"""Machine-checked 4-tier evidence registry for all 76 Microbrains domains (pure stdlib)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .domain_gateway import DomainEnvelopeGateway


def default_tiers_path() -> Path:
    packaged = Path(__file__).resolve().parent / "capability_tiers.json"
    if packaged.is_file():
        return packaged
    return Path(__file__).resolve().parents[2] / "spec" / "capability_tiers.json"


def load_and_verify_capability_tiers(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load `spec/capability_tiers.json` and assert an exact partition of all registered domains."""
    target = Path(path) if path is not None else default_tiers_path()
    data = json.loads(target.read_text(encoding="utf-8"))
    tiers = data.get("tiers") or {}

    registered: Set[str] = set(DomainEnvelopeGateway().list_domains())
    seen: Dict[str, str] = {}
    duplicates: List[str] = []
    counts: Dict[str, int] = {}

    for tier_id, info in tiers.items():
        domains = list(info.get("domains") or [])
        counts[tier_id] = len(domains)
        for dom in domains:
            d = str(dom)
            if d in seen:
                duplicates.append(d)
            seen[d] = tier_id

    missing = sorted(registered - set(seen.keys()))
    phantom = sorted(set(seen.keys()) - registered)
    ok = (not duplicates) and (not missing) and (not phantom) and len(seen) == len(registered)
    return {
        "schema": str(data.get("schema", "")),
        "version": str(data.get("version", "")),
        "ok": ok,
        "total_registered_domains": len(registered),
        "tier_counts": counts,
        "duplicates": duplicates,
        "missing_domains": missing,
        "phantom_domains": phantom,
        "tiers": {
            tid: {"label": info.get("label", tid), "count": len(info.get("domains") or [])}
            for tid, info in tiers.items()
        },
    }
