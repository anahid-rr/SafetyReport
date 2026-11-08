from safety_triage.experiments.baseline.runner import run_baseline


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_baseline("zero_shot", args.limit)


if __name__ == "__main__":
    main()
