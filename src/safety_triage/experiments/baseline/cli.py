"""Command-line entry point for running baseline experiments."""

import argparse

from safety_triage.experiments.baseline.runner import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("approach", choices=["zero_shot", "few_shot"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_baseline(args.approach, args.limit)


if __name__ == "__main__":
    main()
