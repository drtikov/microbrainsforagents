"""Disposable workspace projections, explicit review and reversible visibility."""

from contextlib import closing, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from ..core.runtime_paths import file_lock
from . import ranking

MAX_SOURCE = 2000
MAX_WORKSPACE = 50000


def workspace(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace must be a directory")
    folder = root / ".aetheris" / "recall"
    if folder.resolve() != folder:
        raise ValueError("redirected store")
    for name in ("recall.db", "reviews.json", ".recall.db.lock"):
        if (folder / name).is_symlink():
            raise ValueError("redirected file")
    identity = hashlib.sha256(os.fsencode(os.path.normcase(str(root)))).hexdigest()
    return root, folder / "recall.db", identity


@contextmanager
def connection(path, identity, write=False):
    mode = "rwc" if write else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS owner(id TEXT PRIMARY KEY)")
            if not db.execute("SELECT id FROM owner").fetchone():
                db.execute("INSERT INTO owner VALUES(?)", (identity,))
        if [r[0] for r in db.execute("SELECT id FROM owner")] != [identity]:
            raise ValueError("foreign recall database")
        if write:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sources(path TEXT PRIMARY KEY, run TEXT UNIQUE, head TEXT)"
            )
            ranking.setup(db)
        else:
            db.execute("BEGIN")
        yield db


def remove(db, source):
    if ranking.has_fts(db):
        db.execute(
            "DELETE FROM words WHERE rowid IN (SELECT rowid FROM items WHERE source=?)",
            (source,),
        )
    db.execute("DELETE FROM items WHERE source=?", (source,))
    db.execute("DELETE FROM sources WHERE path=?", (source,))


def index(workspace_path, run, *, dry_run=False):
    from .evidence import inside, project

    root, path, identity = workspace(workspace_path)
    folder = inside(root, run)
    source = folder.relative_to(root).as_posix()
    stats = dict(
        requested=1,
        verified=0,
        quarantined=0,
        deduplicated=0,
        indexed=0,
        dry_run=dry_run,
    )
    try:
        run_id, head, entries, orphan = project(folder, identity)
    except Exception:
        return dict(stats, quarantined=1, reason="unverified_source")
    stats.update(verified=1, quarantined=orphan, available=len(entries))
    if len(entries) > MAX_SOURCE:
        return dict(stats, reason="source_limit")
    if dry_run:
        return stats
    with file_lock(path), connection(path, identity, True) as db:
        other = db.execute(
            "SELECT path FROM sources WHERE run=? AND path<>?", (run_id, source)
        ).fetchone()
        if other:
            raise ValueError("duplicate run identity")
        old = {
            r[0] for r in db.execute("SELECT id FROM items WHERE source=?", (source,))
        }
        if (
            db.execute("SELECT count(*) FROM items").fetchone()[0]
            - len(old)
            + len(entries)
            > MAX_WORKSPACE
        ):
            raise ValueError("workspace limit")
        remove(db, source)
        if entries:
            db.execute("INSERT INTO sources VALUES(?,?,?)", (source, run_id, head))
        for item in entries:
            ranking.add(
                db,
                item["id"],
                source,
                item["signature"],
                item["created"],
                item["body"],
                json.dumps(item),
            )
            stats["deduplicated" if item["id"] in old else "indexed"] += 1
    return stats


def reviews(path, identity):
    file = path.with_name("reviews.json")
    if not file.exists():
        return []
    data = json.loads(file.read_bytes())
    if data["workspace"] != identity:
        raise ValueError("foreign reviews")
    return data["history"]


def _inside_pure(root: Path, rel_or_path) -> Path:
    cand = Path(rel_or_path)
    if not cand.is_absolute():
        cand = root / cand
    resolved = cand.resolve(strict=True)
    if resolved != root and not resolved.is_relative_to(root):
        raise ValueError("source escapes workspace")
    return resolved


def _is_organic_episode_dir(folder: Path) -> bool:
    mp = folder / "meta.json"
    if not mp.is_file():
        return False
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        return isinstance(meta, dict) and meta.get("schema") == "aetheris-organic-episode/v1"
    except (OSError, ValueError):
        return False


def _project_organic_episode(folder: Path, identity: str):
    """Pure-stdlib projector for hash-chained organic session episodes (no Pydantic needed)."""
    from ..core.organic_episodes import EVIDENCE_TIER_ORGANIC, verify_organic_episode_chain

    chain = verify_organic_episode_chain(folder)
    if not chain.get("ok") or chain.get("authority") is not False:
        raise ValueError(f"unverified organic episode: {chain.get('reason')}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    ep_id = str(meta.get("episode_id") or folder.name)
    head = str(chain["head_hash"])
    events = [
        json.loads(ln)
        for ln in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    edited_paths = list(meta.get("edited_paths") or ())
    val_cmd = str(meta.get("validation_command") or "")
    entries = []
    for ev in events:
        if ev.get("type") != "FAILURE":
            continue
        ev_hash = str(ev.get("hash") or "")
        sig = str(ev.get("signature") or "unknown:runtime_error")
        summary = str(ev.get("summary") or "failure").strip()
        fix_note = (
            f"{summary} | repaired in {', '.join(edited_paths[:4])} (validated via `{val_cmd}`)"
            if edited_paths
            else f"{summary} | validated via `{val_cmd}`"
        )
        key = hashlib.sha256(
            json.dumps([identity, ep_id, [ev_hash], 1], sort_keys=True).encode("utf-8")
        ).hexdigest()
        entries.append(
            {
                "id": key,
                "supported_fix": [
                    {
                        "event": head,
                        "artifacts": edited_paths,
                        "evidence_level": EVIDENCE_TIER_ORGANIC,
                        "split": None,
                        "split_artifact_verified": False,
                        "authority": False,
                    }
                ],
                "signature": sig,
                "body": fix_note[:360],
                "created": float(ev.get("ts_ms") or meta.get("created_ts_ms") or 0) / 1000.0,
                "kind": "failure",
                "run_id": ep_id,
                "seq": int(ev.get("seq") or 1),
                "event_hashes": [ev_hash],
                "artifacts": edited_paths,
                "subject": sig,
                "revision": None,
                "split": None,
                "scope": {"evidence_tier": EVIDENCE_TIER_ORGANIC},
                "extraction": 1,
                "run_verdict": "organic_local_pass",
                "evidence_tier": EVIDENCE_TIER_ORGANIC,
                "authority": False,
                "head": head,
            }
        )
    return ep_id, head, entries


def index_organic_episode(workspace_path, episode_dir, *, auto_approve=True, dry_run=False):
    """Index a hash-chained organic session episode directly into `recall.db` without Pydantic."""
    root, path, identity = workspace(workspace_path)
    folder = _inside_pure(root, episode_dir)
    source = folder.relative_to(root).as_posix()
    stats = dict(
        requested=1,
        verified=0,
        quarantined=0,
        deduplicated=0,
        indexed=0,
        item_ids=[],
        dry_run=dry_run,
    )
    try:
        run_id, head, entries = _project_organic_episode(folder, identity)
    except Exception:
        return dict(stats, quarantined=1, reason="unverified_organic_source")
    stats.update(verified=1, available=len(entries))
    if len(entries) > MAX_SOURCE:
        return dict(stats, reason="source_limit")
    if dry_run:
        return stats
    item_ids = []
    with file_lock(path), connection(path, identity, True) as db:
        other = db.execute(
            "SELECT path FROM sources WHERE run=? AND path<>?", (run_id, source)
        ).fetchone()
        if other:
            raise ValueError("duplicate run identity")
        old = {
            r[0] for r in db.execute("SELECT id FROM items WHERE source=?", (source,))
        }
        if (
            db.execute("SELECT count(*) FROM items").fetchone()[0]
            - len(old)
            + len(entries)
            > MAX_WORKSPACE
        ):
            raise ValueError("workspace limit")
        remove(db, source)
        if entries:
            db.execute("INSERT INTO sources VALUES(?,?,?)", (source, run_id, head))
        for item in entries:
            ranking.add(
                db,
                item["id"],
                source,
                item["signature"],
                item["created"],
                item["body"],
                json.dumps(item),
            )
            item_ids.append(item["id"])
            stats["deduplicated" if item["id"] in old else "indexed"] += 1
        if auto_approve and entries:
            existing_hist = reviews(path, identity)
            approved_ids = {
                (c["id"], c["head"]) for c in existing_hist if c.get("action") == "approved"
            }
            now_ts = time.time()
            added_hist = list(existing_hist)
            for item in entries:
                if (item["id"], item["head"]) not in approved_ids:
                    added_hist.append(
                        {
                            "id": item["id"],
                            "head": item["head"],
                            "action": "approved",
                            "ts": now_ts,
                            "until": None,
                            "successor": None,
                        }
                    )
            data = {"workspace": identity, "history": added_hist}
            with tempfile.TemporaryDirectory(dir=path.parent) as temp:
                stage = Path(temp) / "reviews"
                stage.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
                os.replace(stage, path.with_name("reviews.json"))
    stats["item_ids"] = item_ids
    return stats


def verified(root, identity, source, cache):
    if source not in cache:
        try:
            folder = _inside_pure(root, source)
            if _is_organic_episode_dir(folder):
                _, _, entries = _project_organic_episode(folder, identity)
            else:
                from .evidence import inside, project

                _, _, entries, _ = project(
                    inside(root, source), identity, check_index=False
                )
            cache[source] = {e["id"]: e for e in entries}
        except Exception:
            cache[source] = {}
    return cache[source]


def resolve(row, root, identity, cache, history, now):
    if row is None:
        return None
    item = verified(root, identity, row["source"], cache).get(row["id"])
    if not item or item != json.loads(row["data"]):
        return None
    return reviewed(item, history, now)


def reviewed(item, history, now):
    status = "verified"
    expires = None
    successor = None
    for change in history:
        if change["id"] != item["id"] or change["head"] != item["head"]:
            continue
        if change["action"] == "expire":
            expires = change["until"]
        else:
            status = change["action"]
            successor = change["successor"]
            if status == "verified":
                expires = None
    return dict(
        item,
        status=status,
        expires=expires,
        successor=successor,
        expired=expires is not None and expires <= now,
    )


def search(
    workspace_path,
    query,
    *,
    tokens=400,
    limit=5,
    approved=False,
    scope=None,
    lexical=None,
    signature=None,
):
    return batch_search(
        workspace_path,
        [query],
        tokens=tokens,
        limit=limit,
        approved=approved,
        scope=scope,
        lexical=lexical,
        signature=signature,
    )[0]


def batch_search(
    workspace_path,
    queries,
    *,
    tokens=400,
    limit=5,
    approved=False,
    scope=None,
    lexical=None,
    signature=None,
):
    """One offline read transaction. Pin each complete verified source on first use."""
    if not isinstance(queries, (tuple, list)) or not 1 <= len(queries) <= 64:
        raise ValueError("expected 1..64 queries")
    root, path, identity = workspace(workspace_path)
    with connection(path, identity) as db:
        history = reviews(path, identity)
        now = time.time()
        cache = {}

        def lookup(query):
            counts = dict(invalid=0, hidden=0)
            if lexical not in (None, "substring", "fts"):
                raise ValueError("invalid backend")
            if lexical == "fts" and not ranking.has_fts(db):
                raise ValueError("missing FTS5")
            fallback_backend = (
                lexical or ("fts" if ranking.has_fts(db) else "substring")
            )
            sig_query = signature or query
            exact = db.execute(
                "SELECT 1 FROM items WHERE signature=?", (sig_query,)
            ).fetchone()

            seen_bad = set()

            def visible(item_id, source, data):
                if item_id in seen_bad:
                    return 0
                raw = json.loads(data)
                item = reviewed(raw, history, now)
                if (
                    item["expired"]
                    or item["status"] in ("revoked", "superseded")
                    or (approved and item["status"] != "approved")
                    or (
                        scope
                        and any(item["scope"].get(k) != v for k, v in scope.items())
                    )
                ):
                    seen_bad.add(item_id)
                    counts["hidden"] += 1
                    return 0
                live = verified(root, identity, source, cache).get(item_id)
                if not live or live != raw:
                    seen_bad.add(item_id)
                    counts["invalid"] += 1
                    return 0
                return 1

            def run_backend(search_query, backend_name):
                def candidates():
                    for row in ranking.ranked(
                        db, search_query, backend_name, visible=visible
                    ):
                        item = resolve(row, root, identity, cache, history, now)
                        if not item:
                            continue
                        yield dict(item, matched_by=backend_name)

                return ranking.pack(candidates(), tokens, limit)

            if exact:
                packed = run_backend(sig_query, "signature")
                if packed["hits"]:
                    return dict(packed, backend="signature", **counts)
            packed = run_backend(query, fallback_backend)
            return dict(packed, backend=fallback_backend, **counts)

        return [lookup(q) for q in queries]


def explain(workspace_path, key):
    root, path, identity = workspace(workspace_path)
    with connection(path, identity) as db:
        row = db.execute("SELECT * FROM items WHERE id=?", (key,)).fetchone()
        history = reviews(path, identity)
        item = resolve(row, root, identity, {}, history, time.time())
        if not item:
            raise ValueError("missing or invalid evidence")
        cache = {}
        links = [
            r["id"]
            for r in db.execute(
                "SELECT * FROM items WHERE signature=? ORDER BY id LIMIT 128",
                (item["signature"],),
            )
            if resolve(r, root, identity, cache, history, time.time())
        ]
        return dict(
            item, reviews=[r for r in history if r["id"] == key], related_ids=links
        )


def review(workspace_path, key, action, *, until=None, successor=None):
    root, path, identity = workspace(workspace_path)
    if action not in ("approved", "revoked", "verified", "superseded", "expire"):
        raise ValueError("invalid review")
    if action == "expire" and (
        type(until) not in (int, float) or not math.isfinite(until)
    ):
        raise ValueError("invalid expiry")
    with file_lock(path):
        item = explain(root, key)
        if action == "superseded":
            other = explain(root, successor)
            if (
                not item["revision"]
                or key == successor
                or other["expired"]
                or other["status"] != "approved"
                or other["created"] <= item["created"]
                or any(
                    item[k] != other[k]
                    for k in ("kind", "subject", "revision", "scope", "split")
                )
            ):
                raise ValueError("incompatible replacement")
        change = dict(
            id=key,
            head=item["head"],
            action=action,
            ts=time.time(),
            until=until if action == "expire" else None,
            successor=successor if action == "superseded" else None,
        )
        data = dict(workspace=identity, history=reviews(path, identity) + [change])
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            stage = Path(temp) / "reviews"
            stage.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
            os.replace(stage, path.with_name("reviews.json"))
        return change


def maintain(workspace_path, *, apply=False):
    root, path, identity = workspace(workspace_path)

    def inspect(db):
        stale = []
        expired = 0
        history = reviews(path, identity)
        for source in db.execute("SELECT * FROM sources").fetchall():
            rows = list(
                db.execute("SELECT * FROM items WHERE source=?", (source["path"],))
            )
            cache = {}
            items = [
                resolve(r, root, identity, cache, history, time.time()) for r in rows
            ]
            expired += sum(bool(x and x["expired"]) for x in items)
            if not all(items) or (
                not rows and not verified(root, identity, source["path"], cache)
            ):
                stale.append(source["path"])
        if apply:
            for source in stale:
                remove(db, source)
        return dict(
            stale_sources=len(stale),
            expired=expired,
            removed=len(stale) if apply else 0,
        )

    if apply:
        with file_lock(path), connection(path, identity, True) as db:
            return inspect(db)
    with connection(path, identity) as db:
        return inspect(db)


def filter_contradicted_items(items, contradicted_runs=()):
    """Invalidate recall items whose source run is contradicted via KnowledgeStore."""
    bad_runs = {str(r) for r in (contradicted_runs or ()) if str(r)}
    if not bad_runs or not items:
        return list(items), 0
    from ..core.epistemic_lifecycle import (
        EpistemicState,
        KnowledgeObject,
        KnowledgeStore,
    )

    store = KnowledgeStore()
    seen_runs = set()
    item_nodes = []
    for idx, item in enumerate(items):
        run_ref = str(
            item.get("run")
            or item.get("source")
            or item.get("run_id")
            or item.get("head")
            or f"unknown-run-{idx}"
        )
        run_node = f"run:{run_ref}"
        if run_node not in seen_runs:
            seen_runs.add(run_node)
            store.add(
                KnowledgeObject(
                    object_id=run_node,
                    statement=f"Source run {run_ref}",
                    state=EpistemicState.EVIDENCE,
                    evidence_refs=(str(item.get("head") or run_ref),),
                )
            )
        item_node = f"item:{idx}:{item.get('id', idx)}"
        store.add(
            KnowledgeObject(
                object_id=item_node,
                statement=str(item.get("id") or idx),
                state=EpistemicState.CLAIM,
                depends_on=frozenset({run_node}),
            )
        )
        item_nodes.append((item_node, run_ref, item))

    for run_ref in sorted(bad_runs):
        run_node = f"run:{run_ref}"
        if run_node in seen_runs:
            store.contradict(run_node)

    stale_ids = set(store.pending_reevaluation())
    kept = []
    excluded = 0
    for item_node, run_ref, item in item_nodes:
        item_keys = {
            str(item.get(k))
            for k in ("run", "run_id", "source", "head")
            if item.get(k)
        }
        if item_node in stale_ids or (item_keys & bad_runs) or run_ref in bad_runs:
            excluded += 1
        else:
            kept.append(item)
    return kept, excluded


def advisory_failure_recall(
    workspace_path,
    query,
    *,
    tokens=180,
    limit=3,
    contradicted_runs=(),
):
    """Approved-only, token-capped, epistemically filtered, framed advisory recall."""
    from ..core.context_provenance import frame_tool_text

    tok_cap = max(1, min(int(tokens), 180))
    lim_cap = max(1, min(int(limit), 5))
    _, path, identity = workspace(workspace_path)
    if not path.is_file():
        return {
            "hits": [],
            "count": 0,
            "stale_excluded": 0,
            "advisory_text": "",
            "trusted": False,
            "max_tokens": tok_cap,
        }
    expanded_bad = {str(r) for r in (contradicted_runs or ()) if str(r)}
    if expanded_bad:
        with connection(path, identity) as db:
            for row in db.execute("SELECT path, run, head FROM sources"):
                if row["path"] in expanded_bad or row["run"] in expanded_bad or row["head"] in expanded_bad:
                    expanded_bad.update((row["path"], row["run"], row["head"]))
    res = search(
        workspace_path,
        query,
        approved=True,
        tokens=tok_cap,
        limit=lim_cap,
    )
    raw_hits = list(res.get("hits") or [])
    hits, stale_excluded = filter_contradicted_items(raw_hits, expanded_bad)
    lines = []
    for item in hits:
        body = str(item.get("body") or "").strip().replace("\n", " ")[:180]
        src = str(item.get("source") or item.get("run") or "")
        ev_id = str(item.get("id") or "")
        lines.append(f"[{src}:{ev_id}] {body}")
    raw_text = "\n".join(lines)
    advisory_text = frame_tool_text(raw_text) if raw_text else ""
    return {
        "hits": hits,
        "count": len(hits),
        "stale_excluded": stale_excluded,
        "advisory_text": advisory_text,
        "trusted": False,
        "max_tokens": tok_cap,
    }


def _redact_diagnostic_text(text: str) -> str:
    """Scrub secret tokens/credentials from diagnostic episode recall summaries."""
    cleaned = str(text or "")
    try:
        from ..core.dlp_scrubber import scrub_text

        res = scrub_text(cleaned)
        if isinstance(res, dict) and "redacted_text" in res:
            return str(res["redacted_text"])
        if isinstance(res, tuple) and len(res) >= 1:
            return str(res[0])
    except Exception as exc:
        import logging

        logging.getLogger(__name__).debug("dlp_scrubber unavailable, using regex fallback: %s", exc)
    import re as _re

    cleaned = _re.sub(r"\b(?:ghp|gho|sk|pk|xoxb|AIza)[A-Za-z0-9_\-]{12,}\b", "[REDACTED_SECRET]", cleaned)
    cleaned = _re.sub(r"(?i)(password|secret|api[_-]?key|token)\s*[:=]\s*[^\s,;]+", r"\1=[REDACTED]", cleaned)
    return cleaned


def _ensure_episode_vectors_table(db: sqlite3.Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS episode_vectors(
            episode_id TEXT PRIMARY KEY,
            space_id TEXT NOT NULL,
            space_revision INTEGER NOT NULL,
            dimension INTEGER NOT NULL,
            producer_revision TEXT NOT NULL,
            robot_profile_id TEXT NOT NULL,
            outcome_tag TEXT NOT NULL,
            summary_text TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            created_ts REAL NOT NULL
        )
        """
    )


def index_diagnostic_episode_vector(
    workspace_path,
    *,
    episode_id: str,
    space_descriptor: dict,
    summary_vector,
    summary_text: str,
    robot_profile_id: str = "",
    outcome_tag: str = "",
) -> dict:
    """Opt-in workspace-scoped, DLP-scrubbed diagnostic episode vector store (`authority=False`)."""
    from ..core.vector_space_contract import VectorSpaceDescriptor

    desc = VectorSpaceDescriptor.from_mapping(space_descriptor)
    ok_v, err_v = desc.validate_vector_1d(summary_vector, allow_zero_norm=False, require_unit_norm=False)
    if not ok_v:
        raise ValueError(f"invalid diagnostic episode vector: {err_v}")
    vec_f = [float(x) for x in summary_vector]
    norm = math.sqrt(sum(x * x for x in vec_f))
    unit_v = [x / norm for x in vec_f]
    redacted_text = _redact_diagnostic_text(summary_text)
    _, path, identity = workspace(workspace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path), connection(path, identity, True) as db:
        _ensure_episode_vectors_table(db)
        db.execute(
            """
            INSERT OR REPLACE INTO episode_vectors(
                episode_id, space_id, space_revision, dimension, producer_revision,
                robot_profile_id, outcome_tag, summary_text, vector_json, created_ts
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                str(episode_id),
                desc.space_id,
                int(desc.revision),
                int(desc.dimension),
                desc.producer_revision,
                str(robot_profile_id or ""),
                str(outcome_tag or ""),
                redacted_text,
                json.dumps(unit_v, separators=(",", ":")),
                float(time.time()),
            ),
        )
    return {
        "indexed": True,
        "episode_id": str(episode_id),
        "space_digest": desc.descriptor_digest(),
        "redacted_summary": redacted_text,
        "evidence_tier": "diagnostic_vector_recall",
        "authority": False,
    }


def search_diagnostic_episode_vectors(
    workspace_path,
    *,
    space_descriptor: dict,
    query_vector,
    robot_profile_id: str = "",
    top_k: int = 5,
) -> dict:
    """Search redacted diagnostic episode vectors matching exact `VectorSpaceDescriptor` (`authority=False`)."""
    from ..core.vector_space_contract import VectorSpaceDescriptor

    desc = VectorSpaceDescriptor.from_mapping(space_descriptor)
    ok_v, err_v = desc.validate_vector_1d(query_vector, allow_zero_norm=False, require_unit_norm=False)
    if not ok_v:
        raise ValueError(f"invalid query vector: {err_v}")
    qf = [float(x) for x in query_vector]
    qnorm = math.sqrt(sum(x * x for x in qf))
    qu = [x / qnorm for x in qf]

    _, path, identity = workspace(workspace_path)
    if not path.is_file():
        return {"hits": [], "count": 0, "evidence_tier": "diagnostic_vector_recall", "authority": False}

    with connection(path, identity, False) as db:
        has_tbl = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_vectors'"
        ).fetchone()
        if not has_tbl:
            return {"hits": [], "count": 0, "evidence_tier": "diagnostic_vector_recall", "authority": False}
        if robot_profile_id:
            rows = db.execute(
                """
                SELECT episode_id, robot_profile_id, outcome_tag, summary_text, vector_json
                FROM episode_vectors
                WHERE space_id=? AND space_revision=? AND dimension=? AND producer_revision=? AND robot_profile_id=?
                """,
                (desc.space_id, int(desc.revision), int(desc.dimension), desc.producer_revision, str(robot_profile_id)),
            ).fetchall()
        else:
            rows = db.execute(
                """
                SELECT episode_id, robot_profile_id, outcome_tag, summary_text, vector_json
                FROM episode_vectors
                WHERE space_id=? AND space_revision=? AND dimension=? AND producer_revision=?
                """,
                (desc.space_id, int(desc.revision), int(desc.dimension), desc.producer_revision),
            ).fetchall()

    scored = []
    for row in rows:
        vec = json.loads(row["vector_json"])
        if len(vec) != desc.dimension:
            continue
        sim = sum(a * b for a, b in zip(qu, vec))
        scored.append(
            {
                "episode_id": row["episode_id"],
                "robot_profile_id": row["robot_profile_id"],
                "outcome_tag": row["outcome_tag"],
                "summary_text": row["summary_text"],
                "similarity": round(float(sim), 6),
                "evidence_tier": "diagnostic_vector_recall",
                "authority": False,
            }
        )
    scored.sort(key=lambda x: (-x["similarity"], x["episode_id"]))
    hits = scored[: max(1, int(top_k))]
    return {
        "hits": hits,
        "count": len(hits),
        "evidence_tier": "diagnostic_vector_recall",
        "authority": False,
    }
