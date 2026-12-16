from safety_triage.experiments.baseline.runner import run_baseline


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--split",
        choices=["development", "held_out"],
        default="held_out",
        help="Target records from the selected split.",
    )
    parser.add_argument("--seed", type=int, default=7374)
    args = parser.parse_args()
    run_baseline("few_shot", args.limit, args.split, args.seed)


if __name__ == "__main__":
    main()
