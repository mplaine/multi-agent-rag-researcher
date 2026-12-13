"""Run an eval suite, and write a report for the person who runs it.

Example: uv run python -m evals.run --suite e2e --trials 3
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

from evals import report

ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = ROOT / "evals"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an eval suite and write a report."
    )
    parser.add_argument(
        "--suite",
        choices=["e2e", "retriever", "orchestrator", "writer", "verifier"],
        required=True,
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--items", help="Run only these item IDs, separated by commas.")
    parser.add_argument(
        "--record-web",
        action="store_true",
        help="Call Tavily and save the web results of each item.",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save the metrics of this run as the baseline of the suite.",
    )
    args = parser.parse_args(argv)
    if args.record_web and args.trials != 1:
        parser.error("--record-web needs --trials 1.")
    return args


def load_items(suite: str, item_ids: str | None) -> tuple[Path, list[dict[str, Any]]]:
    path = EVALS_DIR / "datasets" / f"{suite}.json"
    records = json.loads(path.read_text())
    if item_ids:
        wanted = set(item_ids.split(","))
        records = [record for record in records if record["id"] in wanted]
        if missing := wanted - {record["id"] for record in records}:
            sys.exit(
                f"These items are not in {path.name}: {', '.join(sorted(missing))}"
            )
    items = [
        {
            "input": record["input"],
            "expected_output": record["expected_output"],
            "metadata": {"item_id": record["id"], **record["metadata"]},
        }
        for record in records
    ]
    return path, items


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def item_row(item_result: Any, trace_url: str | None) -> dict[str, Any]:
    """Make the report row of one item run from its Langfuse SDK result."""
    from evals.evaluators.judges import JUDGE_ERROR

    item = cast(dict[str, Any], item_result.item)
    output = item_result.output
    if not isinstance(output, dict):
        output = {"invalid": "The task returned no output.", "turns": []}
    evaluations = item_result.evaluations
    judge_errors = [e.value for e in evaluations if e.name == JUDGE_ERROR]
    return {
        "item_id": item["metadata"]["item_id"],
        # A verifier item reports under its seeded defect, so the report gives a catch rate for each defect.
        "scenario": item["metadata"].get("defect", item["metadata"]["scenario"]),
        "trial": item["metadata"]["trial"],
        "trace_url": trace_url,
        # A judge error makes the item run invalid, not failed.
        "invalid": output["invalid"]
        or (f"The judge failed: {judge_errors[0]}" if judge_errors else None),
        "turns": output["turns"],
        "judge_usage": [
            (e.metadata["model"], e.metadata["usage"])
            for e in evaluations
            if e.metadata and "usage" in e.metadata
        ],
        "scores": {
            e.name: {"value": e.value, "comment": e.comment or ""}
            for e in evaluations
            if e.name != JUDGE_ERROR
        },
    }


def save_baseline(
    path: Path, metrics: dict[str, Any], gates: list[dict], facts: dict[str, Any]
) -> str:
    """Save the metrics of a run that has no invalid item run and no failed gate."""
    if metrics["invalid_runs"]:
        return "The baseline is not saved, because some item runs are invalid."
    # A failed gate can be noise, for example a slow model API. Such a run must not loosen the gates.
    if any(g["result"] == report.FAIL for g in gates):
        return (
            "The baseline is not saved, because a gate failed. "
            f"To accept a planned change in a relative gate, delete {path.relative_to(ROOT)} and run again."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.baseline_data(metrics, facts), indent=2) + "\n")
    return f"Baseline saved: {path.relative_to(ROOT)}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # The app reads these variables when Python imports it, so the runner sets them first.
    # Its own data folder keeps the eval index apart from the UI and from its Qdrant lock.
    os.environ.setdefault("RAG_RESEARCHER_DATA_DIR", str(ROOT / "data" / "eval"))
    # load_dotenv keeps a variable that exists, so the value in .env does not replace this one.
    os.environ["LANGFUSE_TRACING_ENVIRONMENT"] = "evaluation"

    from langfuse import get_client

    from evals import e2e, orchestrator, retriever, verifier, web, writer
    from evals.evaluators.code import (
        E2E_CHECKS,
        ORCHESTRATOR_CHECKS,
        RETRIEVER_CHECKS,
        VERIFIER_CHECKS,
        WRITER_CHECKS,
    )
    from evals.evaluators.judges import (
        JUDGE_MODEL,
        answer_correct_evaluator,
        citation_supports_claim_evaluator,
        grounded_evaluator,
    )
    from rag_researcher.cli import initialize_app
    from rag_researcher.config import DOCS_DIR, LLM_MODEL, load_environment
    from rag_researcher.retrieval import close_qdrant_client

    load_environment()
    # Only a calibrated judge goes into a suite. Section 5 of evals/PLAN.md gives the calibration.
    judges = [
        answer_correct_evaluator,
        grounded_evaluator,
        citation_supports_claim_evaluator,
    ]
    task, checks, suite_judges = {
        "e2e": (e2e.run_item, E2E_CHECKS, judges),
        "retriever": (retriever.run_item, RETRIEVER_CHECKS, []),
        "orchestrator": (orchestrator.run_item, ORCHESTRATOR_CHECKS, []),
        "writer": (writer.run_item, WRITER_CHECKS, judges),
        "verifier": (verifier.run_item, VERIFIER_CHECKS, judges),
    }[args.suite]
    dataset_path, items = load_items(args.suite, args.items)
    web_client = web.install(record=args.record_web)
    data = [
        {**item, "metadata": {**item["metadata"], "trial": trial}}
        for trial in range(1, args.trials + 1)
        for item in items
    ]
    langfuse = get_client()
    try:
        collection_name = initialize_app(DOCS_DIR)
        print(f"Running {len(data)} item runs. This calls the models and costs money.")
        result = langfuse.run_experiment(
            name=f"rag-researcher/{args.suite}",
            description=f"The {args.suite} suite of evals/PLAN.md",
            # The SDK types are narrower than the plain dicts and functions that it accepts.
            data=cast(Any, data),
            task=cast(Any, partial(task, collection_name=collection_name)),
            evaluators=cast(Any, checks + suite_judges),
            # The local Qdrant client and the shared memory run one item at a time.
            max_concurrency=1,
            metadata={"web_mode": "record" if args.record_web else "replay"},
        )
    finally:
        close_qdrant_client()

    rows = [
        item_row(r, langfuse.get_trace_url(trace_id=r.trace_id))
        for r in result.item_results
    ]
    # The Langfuse SDK leaves out an item run when its task raises an error.
    done = {(row["item_id"], row["trial"]) for row in rows}
    rows += [
        {
            "item_id": d["metadata"]["item_id"],
            "scenario": d["metadata"]["scenario"],
            "trial": d["metadata"]["trial"],
            "trace_url": None,
            "invalid": "The Langfuse SDK has no result for this item run.",
            "turns": [],
            "judge_usage": [],
            "scores": {},
        }
        for d in data
        if (d["metadata"]["item_id"], d["metadata"]["trial"]) not in done
    ]

    now = datetime.now()
    commit = git("rev-parse", "--short", "HEAD")
    facts = {
        "Suite": args.suite,
        "Date": now.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "Dataset": f"{dataset_path.relative_to(ROOT)}, sha256 "
        f"{hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:12]}",
        "Items": f"{len(items)}, of which "
        f"{sum(not i['metadata'].get('reviewer') for i in items)} are not reviewed",
        "Trials": args.trials,
        "Agent model": LLM_MODEL,
        "Judge model": f"{JUDGE_MODEL}, effort medium"
        if suite_judges
        else "None. This suite has no judge.",
        "Web search": "record: live Tavily"
        if args.record_web
        else "replay: recorded results",
        "Git commit": commit
        # A saved baseline of another suite does not change this run.
        + (
            " with uncommitted changes"
            if git("status", "--porcelain", "--", ".", ":(exclude)evals/baselines")
            else ""
        ),
        "Langfuse experiment": result.experiment_url or "n/a",
    }

    baseline_path = EVALS_DIR / "baselines" / f"{args.suite}.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    metrics = report.compute_metrics(rows)
    gates = report.check_gates(metrics, baseline)
    missing_web = (
        sorted(web_client.missing) if isinstance(web_client, web.ReplayClient) else []
    )
    report_path = EVALS_DIR / "reports" / f"{now:%Y%m%d-%H%M%S}-{args.suite}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        report.render(
            facts=facts,
            metrics=metrics,
            gates=gates,
            rows=rows,
            baseline=baseline,
            missing_web=missing_web,
        )
    )
    print(
        report.summary(
            facts=facts,
            metrics=metrics,
            gates=gates,
            path=str(report_path.relative_to(ROOT)),
        )
    )

    if isinstance(web_client, web.RecordingClient):
        for path in web_client.save():
            print(f"Recorded web results: {path.relative_to(ROOT)}")
    if args.save_baseline:
        print(save_baseline(baseline_path, metrics, gates, facts))
    return report.exit_code(metrics, gates)


if __name__ == "__main__":
    sys.exit(main())
