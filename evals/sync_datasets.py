"""Upload the reviewed items of each eval dataset to Langfuse.

Example: uv run python -m evals.sync_datasets
"""

import sys
from typing import Any

from langfuse.api import DatasetStatus, NotFoundError

from evals.run import EVALS_DIR, load_items

DATASET_PREFIX = "rag-researcher"


def sync_suite(client: Any, suite: str) -> str:
    """Upload the reviewed items of one suite. Archive each other item of the Langfuse dataset."""
    name = f"{DATASET_PREFIX}/{suite}"
    _, items = load_items(suite, None)
    try:
        existing = client.get_dataset(name).items
    except NotFoundError:
        client.create_dataset(
            name=name,
            description=f"The reviewed items of evals/datasets/{suite}.jsonl.",
        )
        existing = []

    # The project owner reviews each item before it goes into a dataset.
    reviewed = [item for item in items if item["metadata"].get("reviewer")]
    uploaded = set()
    for item in reviewed:
        # Langfuse needs an item ID that is unique in the project, so the ID starts with the suite.
        item_id = f"{suite}-{item['metadata']['item_id']}"
        uploaded.add(item_id)
        client.create_dataset_item(
            dataset_name=name,
            id=item_id,
            input=item["input"],
            expected_output=item["expected_output"],
            metadata=item["metadata"],
            status=DatasetStatus.ACTIVE,
        )

    stale = [
        old
        for old in existing
        if old.id not in uploaded and old.status != DatasetStatus.ARCHIVED
    ]
    for old in stale:
        client.create_dataset_item(
            dataset_name=name,
            id=old.id,
            input=old.input,
            expected_output=old.expected_output,
            metadata=old.metadata,
            status=DatasetStatus.ARCHIVED,
        )
    return (
        f"{name}: {len(reviewed)} items uploaded, {len(stale)} items archived, "
        f"{len(items) - len(reviewed)} draft items skipped."
    )


def main() -> int:
    from langfuse import get_client

    from rag_researcher.config import load_environment

    load_environment()
    client = get_client()
    for path in sorted((EVALS_DIR / "datasets").glob("*.jsonl")):
        print(sync_suite(client, path.stem))
    return 0


if __name__ == "__main__":
    sys.exit(main())
