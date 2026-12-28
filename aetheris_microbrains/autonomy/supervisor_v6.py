"""Automatic pilot scheduler with deterministic mission and research keys."""

import time
from .deliveries import Host
from .mission_store import Journal
from . import missions
from .verification import digest


def cycle(host, profile, seed=0):
    journal = Journal(host)
    study = None
    if profile == missions.INSPECTION:
        from ..inspection_runtime import PATHS

        cases = list(PATHS)
    elif profile == missions.WORKCELL:
        cases = ["aligned", "jam"]
        with host.registry.transaction() as db:
            row = db.execute("""SELECT stream FROM mission_events e
                WHERE seq IN (4,5) AND json_extract(body,'$.kind')='assessment'
                AND json_extract(body,'$.data.stage')='eligible'
                AND NOT EXISTS (SELECT 1 FROM mission_events later
                    WHERE later.stream=e.stream AND later.seq>e.seq)
                ORDER BY rowid DESC LIMIT 1""").fetchone()
            study = row["stream"] if row else None
    else:
        raise ValueError("unregistered profile")
    outcomes = [
        missions.run(journal, profile, case, seed, study=study) for case in cases
    ]
    result = dict(profile=profile, missions=outcomes)
    if profile == missions.WORKCELL and outcomes[1]["state"] == "abstained":
        from .mission_trials import experiment

        incident = outcomes[1]["head"]
        key = digest(["research-v1", incident])
        history, _ = journal.read(key)
        if history:
            research = history[0]["data"]
        else:
            research = experiment(journal, incident)
            journal.append(key, None, "research", **research)
        result.update(research)
    return result


def command(args):
    op = args.operation
    if op == "supervisor-v6":
        host = Host()
        while True:
            result = cycle(host, args.profile, args.seed)
            if args.once:
                return result
            time.sleep(60)
    journal = Journal(Host(readonly=True))
    if op == "mission-status":
        return missions.status(journal, args.id)
    if op == "replay-mission":
        return missions.replay(journal, args.id)
    if op == "rerun-mission":
        return missions.rerun(journal, args.id)
    events, _ = journal.read(args.id)
    kind = "skill" if op == "skill-lineage" else "experiment"
    if (
        len(events) != 1
        or events[0]["kind"] != kind
        or digest([kind, events[0]["data"]]) != args.id
    ):
        raise ValueError("unknown artifact")
    return events[0]
