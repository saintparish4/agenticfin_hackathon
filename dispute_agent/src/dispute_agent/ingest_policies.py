from __future__ import annotations

import os

from dispute_agent.policy import CogneeClient, DEFAULT_POLICY_PATH


def main() -> int:
    dataset = os.environ.get("COGNEE_DATASET", "agentcircuit-dispute-policies")
    client = CogneeClient.from_env()
    text = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    client.add(text, dataset)
    client.cognify(dataset)
    print(f"Ingested {DEFAULT_POLICY_PATH.name} into Cognee dataset {dataset!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

