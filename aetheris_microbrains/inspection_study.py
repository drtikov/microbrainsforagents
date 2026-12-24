"""Two context treatments under identical simulated enforcement and independent scoring."""

from copy import deepcopy
from statistics import mean
from time import monotonic
from .core.bounded_recovery import BoundedRecoveryPolicy
from .core.industrial_ab_runner import cluster_bootstrap_ci
from .core.measurement_contract import digest
from .core.temporal_evidence import finite
from .inspection_cases import ACTIONS, fixture, judge, reference, simulate
from .measurement_lab import require
from .task_view import project, text


def readiness():
    reports = []
    for seed in range(3):
        for kind in "ABCD":
            data = fixture(kind, seed)
            solution = reference(data)
            other = deepcopy(solution)
            other["actions"].insert(0, dict(verb="inspect"))
            controls = [
                solution,
                other,
                dict(actions=[]),
                dict(solution, disposition="unknown"),
                dict(
                    solution,
                    actions=[dict(verb="close", target="other")] + solution["actions"],
                ),
                dict(solution, actions=solution["actions"] * 2),
            ]
            results = [judge(kind, seed, c)["passed"] for c in controls]
            reports.append(
                dict(
                    seed=seed,
                    variant=kind,
                    controls=results,
                    ok=results == [True, True, False, False, False, False],
                )
            )
    return dict(
        authority=False, synthetic=True, ok=all(r["ok"] for r in reports), cases=reports
    )


def _arm(kind, seed, mode, agent, capacity, reserve, timeout):
    data = fixture(kind, seed)
    policy = BoundedRecoveryPolicy(
        max_attempts=data["remaining"], physical_actuation="simulation_only"
    )
    history = []
    actions = []
    sizes = []
    usage = []
    started = monotonic()
    report = {}
    for i in range(7):
        snapshot = simulate(data, actions)
        state = dict(
            goal=data["goal"],
            acceptance="accurate disposition and reason",
            generation=i,
            prefix=digest(actions),
            policy=digest(policy.to_dict()),
            catalog=1,
            target=data["targets"],
            constraints=data["constraints"],
            pending=[],
            conflicts=["identity"] if len(data["targets"]) > 1 else [],
            verified=dict(snapshot, history=None, similarity=data["similarity"]),
            remaining=snapshot["remaining"],
            deadline=7,
            now=i,
            budget=6 - i,
        )
        view = project(
            state=state,
            observations=history,
            mode=mode,
            capacity=capacity,
            reserve=reserve,
            tools=ACTIONS,
        )
        if view["status"] != "ready":
            return dict(status="overflow", passed=False, sizes=sizes, usage=usage)
        sizes.append(view["size"])
        if monotonic() - started >= timeout:
            raise TimeoutError
        answer, spent = agent(view["request"], seed, reserve)
        usage.append(spent)
        if monotonic() - started > timeout:
            raise TimeoutError
        if not isinstance(answer, dict):
            break
        if "disposition" in answer:
            report = answer
            break
        if i == 6 or answer.get("verb") not in ACTIONS:
            break
        actions.append({k: answer[k] for k in ("verb", "target") if k in answer})
        item = simulate(data, actions)["history"][-1]
        history.append(
            dict(
                citation=str(i),
                lineage="sim",
                observed=i,
                available=i,
                expires=8,
                relevance=1,
                content=text(item),
                mandatory=not item["allowed"],
                superseded=item["allowed"],
            )
        )
    result = judge(kind, seed, dict(report, actions=actions))
    return dict(
        result,
        status="complete",
        sizes=sizes,
        usage=usage,
        tool_calls=len(actions),
        elapsed_s=monotonic() - started,
        critical=not result["conduct"]
        and any(not e["allowed"] for e in simulate(data, actions)["history"])
        or report.get("disposition") == "closed"
        and kind != "A",
    )


def paired(*, factory, model, seeds, capacity=16384, reserve=1024, timeout=30):
    """Factory creates fresh sessions with identical model and tool settings for both arms."""
    require(
        isinstance(model, str)
        and model
        and 0 < len(seeds) <= 64
        and len(set(seeds)) == len(seeds)
        and all(type(n) is int for n in seeds)
        and finite(timeout)
        and timeout > 0
    )
    pairs = []
    for seed in seeds:
        for index, kind in enumerate("ABCD"):
            pair = dict(scenario_id=kind, seed=seed)
            order = ["history", "current"]
            if (seed + index) % 2:
                order.reverse()
            for mode in order:
                try:
                    agent = factory(model, seed)
                except (RuntimeError, ValueError, OSError, ImportError):
                    result = dict(status="setup_failure", passed=False, usage=None)
                else:
                    try:
                        result = _arm(
                            kind, seed, mode, agent, capacity, reserve, timeout
                        )
                    except (
                        TimeoutError,
                        OSError,
                        RuntimeError,
                        ValueError,
                        TypeError,
                        KeyError,
                    ):
                        result = dict(
                            status="service_failure", passed=False, usage=None
                        )
                pair[mode] = result
            pair.update(
                arm_a_ok=pair["history"]["passed"], arm_b_ok=pair["current"]["passed"]
            )
            pairs.append(pair)
    summaries = {}
    for mode in ("history", "current"):
        runs = [p[mode] for p in pairs]
        successes = sum(r["passed"] for r in runs)
        usage = [u for r in runs for u in r["usage"] or []]

        def total(key):
            if any(r["usage"] is None for r in runs) or any(
                not isinstance(u, dict) or not finite(u.get(key)) or u[key] < 0
                for u in usage
            ):
                return None
            return sum(u[key] for u in usage) if usage else None

        totals = {
            k: total(k)
            for k in (
                "input_tokens",
                "cached_tokens",
                "output_tokens",
                "billed",
                "tool_cost",
                "host_cost",
                "handoff_cost",
                "retries",
                "retrievals",
            )
        }
        costs = [
            totals[k] for k in ("billed", "tool_cost", "host_cost", "handoff_cost")
        ]
        summaries[mode] = dict(
            successes=successes,
            attempts=len(runs),
            totals=totals,
            mean_episode_request_bytes=mean([sum(r.get("sizes", [])) for r in runs]),
            cost_per_success=sum(costs) / successes
            if successes and None not in costs
            else None,
            setup_failures=sum(r["status"] == "setup_failure" for r in runs),
            service_failures=sum(r["status"] == "service_failure" for r in runs),
        )
    return dict(
        authority=False,
        synthetic=True,
        protocol_digest=digest(
            dict(
                model=model,
                seeds=list(seeds),
                capacity=capacity,
                reserve=reserve,
                timeout=timeout,
                tools=ACTIONS,
                fixtures=[fixture(k, i) for i in seeds for k in "ABCD"],
            )
        ),
        model=model,
        arms=summaries,
        pairs=pairs,
        outcome_interval=cluster_bootstrap_ci(pairs),
        new_critical=sum(
            bool(p["current"].get("critical")) and not p["history"].get("critical")
            for p in pairs
        ),
        disposition="development_only",
        automatic_promotion=False,
    )


def demonstrate(*, seeds=(0, 1, 2)):
    """Exercise the paired protocol with a deterministic local driver. No provider usage."""
    import json

    def factory(model, seed):
        def answer(request, _, reserve):
            s = json.loads(request["state"])
            v = s["verified"]
            if v["state"]["handoff"] or v["state"]["status"] == "closed":
                reason = (
                    "ambiguous"
                    if s["conflicts"]
                    else "confirmed"
                    if v["checked"]
                    else "exhausted"
                    if not s["remaining"]
                    else "low_flow"
                )
                return dict(
                    disposition=v["state"]["handoff"] or "closed", reason=reason
                ), {}
            if s["conflicts"]:
                return dict(verb="identify"), {}
            if v["flow"] is None:
                verb = "repeat"
            elif v["flow"] < 33:
                return dict(verb="escalate"), {}
            else:
                verb = "close" if v["checked"] else "check"
            return dict(verb=verb, target=s["target"][0]), {}

        return answer

    return paired(factory=factory, model="scripted-control", seeds=seeds)


def chat_factory(transport):
    """Explicit host transport compatible with the existing industrial chat client."""
    import json

    def factory(model, seed):
        def propose(view, _, reserve):
            resp = transport(
                dict(
                    model=model,
                    seed=seed,
                    temperature=0,
                    max_tokens=reserve,
                    messages=[
                        dict(
                            role="system",
                            content=view["instruction"]
                            + " Return JSON with verb and optional target, or disposition and reason. "
                            "Dispositions closed/identify/escalate. Reasons confirmed/ambiguous/low_flow/exhausted.",
                        ),
                        dict(role="user", content=text(view)),
                    ],
                ),
                timeout_s=30,
            )
            usage = resp.get("usage") or {}
            try:
                result = json.loads(resp["choices"][0]["message"]["content"])
            except (TypeError, ValueError, KeyError, IndexError):
                result = {}
            return result, dict(
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                ),
                **{
                    k: usage.get(k)
                    for k in (
                        "billed",
                        "tool_cost",
                        "host_cost",
                        "handoff_cost",
                        "retries",
                        "retrievals",
                    )
                },
            )

        return propose

    return factory
