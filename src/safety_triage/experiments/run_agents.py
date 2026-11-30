"""Command-line entry point for the agentic pipeline experiment."""

import argparse

from safety_triage.experiments.agents.runner import run_agents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_agents(args.limit)


if __name__ == "__main__":
    main()
