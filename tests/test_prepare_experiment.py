import pandas as pd

from safety_triage.data.prepare_experiment import prepare_experiment


def test_split_is_reproducible_and_complete(tmp_path):
    records = pd.DataFrame(
        [
            {
                "ID": str(index),
                "FinalNarrative": f"A sufficiently detailed narrative number {index} with injury evidence.",
                "EventTitle": "Fall",
                "Part_of_Body_Title": "Back",
                "NatureTitle": "Fracture",
                "BodyPartGroup": "Back" if index % 10 else "Arm",
            }
            for index in range(20)
        ]
    )
    records.loc[records.index % 10 == 0, "BodyPartGroup"] = "Arm"
    sample_path = tmp_path / "sample.csv"
    records.to_csv(sample_path, index=False)

    development, held_out = prepare_experiment(
        sample_path,
        tmp_path / "processed",
        development_fraction=0.70,
        random_seed=7374,
    )

    assert len(development) == 14
    assert len(held_out) == 6
    assert set(development["ID"]).isdisjoint(held_out["ID"])
    assert len(set(development["ID"]) | set(held_out["ID"])) == 20
