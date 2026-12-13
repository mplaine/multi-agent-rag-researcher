"""Calibrate one judge against the labels of the project owner.

Example: uv run python -m evals.calibrate --judge answer_correct

The labels are in evals/calibration/<judge>.json. Each item gives the keyword arguments of the judge as its
input, and the correct verdict as expected_output.passed.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, cast

from evals import report

CALIBRATION_DIR = Path(__file__).parent / "calibration"
# Section 5 of evals/PLAN.md accepts a judge at this agreement in each outcome class.
MIN_AGREEMENT = 0.85


def load_items(judge: str) -> list[dict[str, Any]]:
    records = json.loads((CALIBRATION_DIR / f"{judge}.json").read_text())
    return [
        {
            "input": record["input"],
            "expected_output": record["expected_output"],
            "metadata": {"item_id": record["id"], **record["metadata"]},
        }
        for record in records
    ]


def summarize(judge: str, model: str, rows: list[dict[str, Any]]) -> tuple[str, int]:
    """Return the calibration summary and the exit code: 0 accepted, 1 not accepted, 2 invalid runs."""
    lines = [f"Calibration of {judge}: {len(rows)} items."]
    accepted = True
    for label, name in ((True, "pass"), (False, "fail")):
        scored = [r for r in rows if r["expected"] is label and not r["invalid"]]
        agreed = sum(r["actual"] is label for r in scored)
        share = agreed / len(scored) if scored else 0.0
        accepted &= share >= MIN_AGREEMENT
        lines.append(
            f"  Agreement on the {name} labels: {share:.0%} ({agreed}/{len(scored)})"
        )
    invalid = [r for r in rows if r["invalid"]]
    drafts = sum(not r["reviewed"] for r in rows)
    cost = sum(report.usage_cost(model, r["usage"]) or 0 for r in rows if r["usage"])
    lines.append(f"  Invalid runs: {len(invalid)}. Judge cost: ${cost:.4f}.")
    if drafts:
        lines.append(
            f"  {drafts} labels are not reviewed. The judge is not accepted before the review."
        )
    mismatches = [
        r for r in rows if not r["invalid"] and r["actual"] is not r["expected"]
    ]
    for r in mismatches:
        lines.append(
            f"  MISMATCH {r['item_id']}: label {r['expected']}, judge {r['actual']}. {r['reason']}"
        )
    for r in invalid:
        lines.append(f"  INVALID {r['item_id']}: {r['invalid']}")
    accepted = accepted and not drafts
    lines.append(
        f"Verdict: the judge is {'accepted' if accepted else 'not accepted'} "
        f"(limit: {MIN_AGREEMENT:.0%} in each class)."
    )
    return "\n".join(lines), 2 if invalid else (0 if accepted else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate one judge.")
    parser.add_argument("--judge", required=True)
    args = parser.parse_args(argv)
    os.environ["LANGFUSE_TRACING_ENVIRONMENT"] = "evaluation"

    from langfuse import Evaluation, get_client

    from evals.evaluators.judges import JUDGE_MODEL, JUDGES, JudgeError
    from rag_researcher.config import load_environment

    load_environment()
    judge = JUDGES[args.judge]

    def task(*, item: dict[str, Any], **_: Any) -> dict[str, Any]:
        try:
            verdict, usage = judge(**item["input"])
        except JudgeError as error:
            return {"invalid": str(error), "usage": None}
        return {"invalid": None, **verdict.model_dump(), "usage": usage}

    def output_correct(
        *, output: dict[str, Any], expected_output: dict[str, Any], **_: Any
    ) -> Evaluation | list[Evaluation]:
        if output["invalid"]:
            return []
        return Evaluation(
            name=f"{args.judge}-judge-output-correct",
            value=output["passed"] == expected_output["passed"],
            data_type="BOOLEAN",
        )

    items = load_items(args.judge)
    print(
        f"Running the judge on {len(items)} items. This calls the judge model and costs money."
    )
    langfuse = get_client()
    result = langfuse.run_experiment(
        name=f"judge-calibration/{args.judge}",
        description=f"The calibration of the {args.judge} judge",
        data=cast(Any, items),
        task=cast(Any, task),
        evaluators=cast(Any, [output_correct]),
        max_concurrency=4,
        metadata={"judge_model": JUDGE_MODEL},
    )
    rows = []
    for item_result in result.item_results:
        item = cast(dict[str, Any], item_result.item)
        output = item_result.output
        if not isinstance(output, dict):
            output = {"invalid": "The task returned no output.", "usage": None}
        rows.append(
            {
                "item_id": item["metadata"]["item_id"],
                "expected": item["expected_output"]["passed"],
                "actual": output.get("passed"),
                "reason": output.get("reason", ""),
                "invalid": output["invalid"],
                "usage": output["usage"],
                "reviewed": bool(item["metadata"].get("reviewer")),
            }
        )
    text, code = summarize(args.judge, JUDGE_MODEL, rows)
    print(text)
    print(f"Langfuse: {result.experiment_url or 'n/a'}")
    langfuse.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
