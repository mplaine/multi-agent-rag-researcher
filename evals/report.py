"""The metrics, the gates and the report of an eval run.

The functions read plain data: one row for each item run. A row has the keys item_id,
scenario, trial, trace_url, invalid, turns and scores.
"""

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

# The prices in dollars for each million tokens: input, cached input and output.
# ponytail: copied from the Langfuse model definitions on 2026-12-12.
# If the prices change often, read them from the Langfuse models API.
PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
}

# The minimum pass rate of each score. The project owner approved these gates on 2026-12-12.
ABSOLUTE_GATES = {
    "refusal_exact": 1.0,
    "citations_from_evidence": 1.0,
    "final_is_verified": 1.0,
    "completed": 1.0,
    "route_correct": 0.95,
}
MAX_RATE_DROP = 0.05
MAX_RISE = 0.20
# A median latency far below 1 s varies by more than 20% from run to run.
MIN_LATENCY_RISE_S = 0.5

PASS, FAIL, NOT_CHECKED = "PASS", "FAIL", "NOT CHECKED"


def price(model: str) -> tuple[float, float, float] | None:
    name = model.removeprefix("openai/").removeprefix("anthropic/")
    return next((p for prefix, p in PRICES.items() if name.startswith(prefix)), None)


def usage_cost(model: str, counts: dict[str, int]) -> float | None:
    rates = price(model)
    if rates is None:
        return None
    input_rate, cached_rate, output_rate = rates
    uncached = counts["input"] - counts["cached"]
    dollars = (
        uncached * input_rate
        + counts["cached"] * cached_rate
        + counts["output"] * output_rate
    )
    return dollars / 1_000_000


def turn_cost(turn: dict[str, Any], *, cache: bool = True) -> float:
    """Return the cost of a turn. If cache is False, each input token has the input price."""
    return sum(
        usage_cost(model, c if cache else c | {"cached": 0}) or 0
        for model, c in turn["usage"].items()
    )


def run_passed(row: dict[str, Any]) -> bool:
    """An item run passes when each of its scores passes."""
    return all(score["value"] == 1 for score in row["scores"].values())


def rate(passed: int, total: int) -> float | None:
    return passed / total if total else None


def usage_totals(
    usages: Iterable[tuple[str, dict[str, int]]],
) -> dict[str, dict[str, Any]]:
    """Add the token counts of each model, and give the cost of each model."""
    models: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"input": 0, "cached": 0, "output": 0}
    )
    for model, usage in usages:
        for key in ("input", "cached", "output"):
            models[model][key] += usage[key]
    for model, usage in models.items():
        usage["cost"] = usage_cost(model, usage)
    return dict(models)


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if not row["invalid"]]

    # The key is (score, scenario) or (score, "all"). The value is [passed, total].
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in valid:
        for name, score in row["scores"].items():
            for key in ((name, "all"), (name, row["scenario"])):
                counts[key][0] += score["value"] == 1
                counts[key][1] += 1
    scores = sorted({name for name, _ in counts})

    # pass^k uses only the items that have no invalid trial.
    runs_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        runs_by_item[row["item_id"]].append(row)
    complete = [
        runs
        for runs in runs_by_item.values()
        if not any(run["invalid"] for run in runs)
    ]

    # The latency and the cost of a turn use the valid item runs.
    # The total cost uses all turns, because each turn costs money.
    valid_turns = [turn for row in valid for turn in row["turns"]]
    latencies = sorted(turn["latency_s"] for turn in valid_turns)
    models = usage_totals(
        (model, usage)
        for row in rows
        for turn in row["turns"]
        for model, usage in turn["usage"].items()
    )
    # The judge cost is apart, so the cost of a turn and the cost gate measure only the agents.
    judge_models = usage_totals(u for row in rows for u in row.get("judge_usage", []))
    agent_cost = sum(usage["cost"] or 0 for usage in models.values())
    judge_cost = sum(usage["cost"] or 0 for usage in judge_models.values())

    return {
        "item_runs": len(rows),
        "invalid_runs": len(rows) - len(valid),
        "trials": max((row["trial"] for row in rows), default=0),
        "scores": scores,
        # Sort by the number, so that S10 comes after S9.
        "scenarios": sorted(
            {row["scenario"] for row in rows}, key=lambda s: (len(s), s)
        ),
        "counts": counts,
        "pass_rates": {name: rate(*counts[(name, "all")]) for name in scores},
        "task_success": rate(sum(run_passed(row) for row in valid), len(valid)),
        "pass_k": rate(
            sum(all(run_passed(run) for run in runs) for runs in complete),
            len(complete),
        ),
        "turns": len(valid_turns),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "p95_latency_s": (
            latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
        ),
        "mean_cost_per_turn": (
            sum(turn_cost(turn) for turn in valid_turns) / len(valid_turns)
            if valid_turns
            else None
        ),
        # The cost gate uses this cost, because the OpenAI prompt cache does not change it.
        # In two writer runs on 2026-12-13, the cache held almost all or 67% of the input.
        # The runs cost $0.0016 and $0.0050.
        "mean_uncached_cost_per_turn": (
            sum(turn_cost(turn, cache=False) for turn in valid_turns) / len(valid_turns)
            if valid_turns
            else None
        ),
        "agent_cost": agent_cost,
        "judge_cost": judge_cost,
        "total_cost": agent_cost + judge_cost,
        "models": models,
        "judge_models": judge_models,
        "unknown_prices": sorted(
            m for m, u in (models | judge_models).items() if u["cost"] is None
        ),
    }


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def dollars(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} s"


def gate(name: str, value: Any, value_text: str, limit: str, passed: bool) -> dict:
    result = NOT_CHECKED if value is None else PASS if passed else FAIL
    return {"gate": name, "result": result, "value": value_text, "limit": limit}


def check_gates(metrics: dict[str, Any], baseline: dict[str, Any] | None) -> list[dict]:
    rates = metrics["pass_rates"]
    gates = [
        gate(
            f"{name} pass rate",
            rates.get(name),
            percent(rates.get(name)),
            f">= {percent(limit)}",
            (rates.get(name) or 0) >= limit,
        )
        for name, limit in ABSOLUTE_GATES.items()
        # A suite has a gate only for the checks that it runs.
        if name in metrics["scores"]
    ]
    base_rates = (baseline or {}).get("pass_rates", {})
    relative = [
        (
            f"{name} pass rate",
            rates[name],
            base_rates.get(name),
            percent,
            -MAX_RATE_DROP,
            0.0,
        )
        for name in metrics["scores"]
        if name not in ABSOLUTE_GATES
    ]
    relative += [
        (label, metrics[key], (baseline or {}).get(key), fmt, None, min_rise)
        for key, label, fmt, min_rise in (
            (
                "mean_uncached_cost_per_turn",
                "Mean uncached cost of a turn",
                dollars,
                0.0,
            ),
            (
                "median_latency_s",
                "Median latency of a turn",
                seconds,
                MIN_LATENCY_RISE_S,
            ),
        )
    ]
    # A pass rate can drop by 5 points. The cost and the latency can rise by 20%.
    # The latency can always rise by 0.5 s, so the network noise of a fast suite does not fail the gate.
    for name, value, base, fmt, drop, min_rise in relative:
        if base is None or value is None:
            limit = "needs a baseline" if base is None else "no value in this run"
            gates.append(gate(name, None, fmt(value), limit, False))
        elif drop is not None:
            limit = base + drop
            gates.append(
                gate(name, value, fmt(value), f">= {fmt(limit)}", value >= limit)
            )
        else:
            limit = max(base * (1 + MAX_RISE), base + min_rise)
            gates.append(
                gate(name, value, fmt(value), f"<= {fmt(limit)}", value <= limit)
            )
    return gates


def exit_code(metrics: dict[str, Any], gates: list[dict]) -> int:
    """Return 2 if an item run is invalid, 1 if a gate fails, and 0 if all gates pass."""
    if metrics["invalid_runs"]:
        return 2
    return 1 if any(g["result"] == FAIL for g in gates) else 0


def baseline_data(metrics: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "pass_rates",
        "task_success",
        "pass_k",
        "mean_cost_per_turn",
        "mean_uncached_cost_per_turn",
    )
    return {
        "created": facts["Date"],
        "git_commit": facts["Git commit"],
        **{key: metrics[key] for key in (*keys, "median_latency_s")},
    }


def table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def link(url: str | None) -> str:
    return f"[trace]({url})" if url else "n/a"


def render(
    *,
    facts: dict[str, Any],
    metrics: dict[str, Any],
    gates: list[dict],
    rows: list[dict[str, Any]],
    baseline: dict[str, Any] | None,
    missing_web: list[str],
) -> str:
    counts = metrics["counts"]
    columns = ["all", *metrics["scenarios"]]

    def pass_cell(name: str, column: str) -> str:
        passed, total = counts.get((name, column), (0, 0))
        return f"{percent(rate(passed, total))} ({passed}/{total})" if total else ""

    k = metrics["trials"]
    parts = [
        f"# Eval report: {facts['Suite']}, {facts['Date']}",
        "## Gates",
        table(
            ["Gate", "Result", "Value", "Limit"],
            [[g["gate"], g["result"], g["value"], g["limit"]] for g in gates],
        ),
        "## Run facts",
        table(["Fact", "Value"], [[key, value] for key, value in facts.items()]),
        "## Scores",
        "An item run passes when each of its scores passes. "
        f"Task success is the share of valid item runs that pass: {percent(metrics['task_success'])}. "
        f"pass^{k} is the share of items that pass in each of their trials: {percent(metrics['pass_k'])}.",
        table(
            ["Score", *columns],
            [
                [name] + [pass_cell(name, c) for c in columns]
                for name in metrics["scores"]
            ],
        ),
        "## Cost and latency",
        table(
            ["Metric", "Value"],
            [
                ["Turns in valid item runs", metrics["turns"]],
                ["Median latency of a turn", seconds(metrics["median_latency_s"])],
                [
                    "95th percentile latency of a turn",
                    seconds(metrics["p95_latency_s"]),
                ],
                ["Mean cost of a turn", dollars(metrics["mean_cost_per_turn"])],
                ["Agent cost of the run", dollars(metrics["agent_cost"])],
                ["Judge cost of the run", dollars(metrics["judge_cost"])],
                ["Total cost of the run", dollars(metrics["total_cost"])],
            ],
        ),
        table(
            [
                "Role",
                "Model",
                "Input tokens",
                "Cached input tokens",
                "Output tokens",
                "Cost",
            ],
            [
                [role, m, u["input"], u["cached"], u["output"], dollars(u["cost"])]
                for role, key in (("agent", "models"), ("judge", "judge_models"))
                for m, u in sorted(metrics[key].items())
            ],
        ),
    ]
    if metrics["unknown_prices"]:
        parts.append(
            f"The price table has no price for {', '.join(metrics['unknown_prices'])}. "
            "The cost leaves out these models."
        )

    parts.append("## Baseline comparison")
    if baseline:
        base_rates = baseline.get("pass_rates", {})
        compare = [
            [
                name,
                percent(base_rates.get(name)),
                percent(rate_now),
                points(rate_now, base_rates.get(name)),
            ]
            for name, rate_now in metrics["pass_rates"].items()
        ]
        compare += [
            [
                label,
                fmt(baseline.get(key)),
                fmt(metrics[key]),
                change(metrics[key], baseline.get(key)),
            ]
            for key, label, fmt in (
                ("mean_cost_per_turn", "Mean cost of a turn", dollars),
                (
                    "mean_uncached_cost_per_turn",
                    "Mean uncached cost of a turn",
                    dollars,
                ),
                ("median_latency_s", "Median latency of a turn", seconds),
            )
        ]
        parts.append(
            f"Baseline: commit {baseline.get('git_commit')}, {baseline.get('created')}."
        )
        parts.append(table(["Metric", "Baseline", "This run", "Change"], compare))
    else:
        parts.append(
            "No baseline exists. Run the suite on main with --save-baseline to make one."
        )

    failed = [
        [
            row["item_id"],
            row["trial"],
            row["scenario"],
            ", ".join(n for n, s in row["scores"].items() if s["value"] != 1),
            "; ".join(s["comment"] for s in row["scores"].values() if s["value"] != 1),
            link(row["trace_url"]),
        ]
        for row in rows
        if not row["invalid"] and not run_passed(row)
    ]
    parts += [
        "## Failed items",
        table(
            ["Item", "Trial", "Scenario", "Failed scores", "Comments", "Trace"], failed
        )
        if failed
        else "No valid item run failed.",
    ]
    invalid = [
        [row["item_id"], row["trial"], row["invalid"], link(row["trace_url"])]
        for row in rows
        if row["invalid"]
    ]
    parts += [
        "## Invalid item runs",
        table(["Item", "Trial", "Cause", "Trace"], invalid) if invalid else "None.",
        "## Missing web results",
        "These items called web_search, but no recorded results exist for them: "
        + ", ".join(missing_web)
        if missing_web
        else "None.",
    ]
    return "\n\n".join(parts) + "\n"


def points(now: float | None, base: float | None) -> str:
    if now is None or base is None:
        return "n/a"
    return f"{(now - base) * 100:+.0f} points"


def change(now: float | None, base: float | None) -> str:
    if now is None or not base:
        return "n/a"
    return f"{now / base - 1:+.0%}"


def summary(
    *, facts: dict[str, Any], metrics: dict[str, Any], gates: list[dict], path: str
) -> str:
    results = [g["result"] for g in gates]
    lines = [
        f"Eval run {facts['Suite']}: {metrics['item_runs']} item runs, "
        f"{metrics['invalid_runs']} invalid.",
        f"Gates: {results.count(PASS)} pass, {results.count(FAIL)} fail, "
        f"{results.count(NOT_CHECKED)} not checked.",
    ]
    lines += [
        f"  FAIL {g['gate']}: {g['value']} (limit {g['limit']})"
        for g in gates
        if g["result"] == FAIL
    ]
    lines += [
        f"Task success: {percent(metrics['task_success'])}. "
        f"pass^{metrics['trials']}: {percent(metrics['pass_k'])}. "
        f"Run cost: {dollars(metrics['total_cost'])} "
        f"(agents {dollars(metrics['agent_cost'])}, judge {dollars(metrics['judge_cost'])}).",
        f"Report: {path}",
        f"Langfuse: {facts['Langfuse experiment']}",
    ]
    return "\n".join(lines)
