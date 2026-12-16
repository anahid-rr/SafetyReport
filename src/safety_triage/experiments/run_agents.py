"""Command-line entry point for the agentic pipeline experiment."""

import argparse

from safety_triage.experiments.agents.runner import run_agents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--split",
        choices=["development", "held_out"],
        default="held_out",
        help="Target records to run the pipeline on (default: held_out).",
    )
    parser.add_argument(
        "--few-shot",
        action="store_true",
        help="Include development-set label examples in the extractor prompt.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Run only the extractor stage (one request per record, without retries).",
    )
    args = parser.parse_args()
    run_agents(
        args.limit,
        few_shot=args.few_shot,
        split=args.split,
        extract_only=args.extract_only,
    )


if __name__ == "__main__":
    main()
