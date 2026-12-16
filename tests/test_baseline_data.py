import json

import pandas as pd

from safety_triage.experiments.baseline.data import (
    load_baseline_data,
    select_label_mixed_sample,
)


def _records(ids, split):
    labels = [
        ("Fall", "Arm", "Fracture"),
        ("Struck", "Back", "Sprain / Strain / Tear"),
        ("Fall", "Back", "Sprain / Strain / Tear"),
        ("Struck", "Arm", "Fracture"),
    ]
    return pd.DataFrame(
        [
            {
                "ID": incident_id,
                "FinalNarrative": f"Incident narrative {incident_id}",
                "EventGroup": label[0],
                "BodyPartGroup": label[1],
                "NatureGroup": label[2],
                "split": split,
            }
            for incident_id, label in zip(ids, labels)
        ]
    )


def test_label_mixed_sample_is_reproducible_and_covers_labels():
    records = _records(["1", "2", "3", "4"], "development")

    sample = select_label_mixed_sample(records, limit=3, seed=19)
    repeat = select_label_mixed_sample(records, limit=3, seed=19)

    assert sample["ID"].tolist() == repeat["ID"].tolist()
    for column in ("EventGroup", "BodyPartGroup", "NatureGroup"):
        assert set(sample[column]) == set(records[column])


def test_development_targets_are_review_filtered_and_not_demonstrations(
    tmp_path, monkeypatch
):
    development = _records(["1", "2", "3", "4"], "development")
    flagged = pd.DataFrame(
        [
            {
                "ID": "5",
                "FinalNarrative": "Ambiguous review case",
                "EventGroup": "Other / Unspecified",
                "BodyPartGroup": "Shoulder",
                "NatureGroup": "Burn / Corrosion",
                "split": "development",
            }
        ]
    )
    held_out = _records(["6", "7", "8", "9"], "held_out")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    pd.concat([development, flagged], ignore_index=True).to_csv(
        processed / "development_grouped.csv", index=False
    )
    held_out.to_csv(processed / "held_out_grouped.csv", index=False)
    pd.DataFrame([{"ID": "5", "Dimension": "EventGroup"}]).to_csv(
        processed / "group_mapping_review.csv", index=False
    )
    (processed / "labels_grouped.json").write_text(
        json.dumps({"EventGroup": [], "BodyPartGroup": [], "NatureGroup": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "safety_triage.experiments.baseline.data.PROJECT_ROOT", tmp_path
    )

    examples, targets, _ = load_baseline_data(
        limit=3,
        split="development",
        seed=19,
    )

    assert len(targets) == 3
    assert "5" not in set(targets["ID"])
    assert set(targets["ID"]).isdisjoint(set(examples["ID"]))
    assert "5" not in set(examples["ID"])
