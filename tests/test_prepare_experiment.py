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
    assert set(development["BodyPartGroup"]) == {"Back"}
    assert set(held_out["BodyPartGroup"]) == {"Back"}
    assert (tmp_path / "processed" / "development_grouped.csv").exists()


def test_review_mapping_preserves_existing_official_label():
    from safety_triage.data.prepare_experiment import _map_records

    records = pd.DataFrame(
        [
            {
                "Event": "2732",
                "EventTitle": "Struck by vehicle after falling or jumping",
                "EventGroup": "Struck",
                "Part_of_Body": "420",
                "Part_of_Body_Title": "Arm(s)",
                "BodyPartGroup": "Arm",
                "Nature": "1442",
                "NatureTitle": "Sprains, strains, minor tears",
                "NatureGroup": "Sprain / Strain / Tear",
            }
        ]
    )

    mapped = _map_records(records)

    assert mapped.loc[0, "EventGroup"] == "Struck"


def test_existing_split_remapping_preserves_membership_and_writes_audits(tmp_path):
    from safety_triage.data.prepare_experiment import prepare_grouped_existing_splits

    ids = ["1", "2", "3", "4"]
    split_records = pd.DataFrame(
        [
            {
                "ID": "1",
                "FinalNarrative": "An employee had an incident.",
                "EventTitle": "Contact incidents unspecified",
                "Part_of_Body_Title": "Arm(s) unspecified",
                "NatureTitle": "Electrocution, electric shock",
                "EventGroup": "Other / Unspecified",
                "BodyPartGroup": "Arm",
                "NatureGroup": "Cut / Laceration / Puncture",
                "split": "development",
            },
            {
                "ID": "2",
                "FinalNarrative": "An employee fell.",
                "EventTitle": "Fall on same level due to slip or trip",
                "Part_of_Body_Title": "Jaw, chin",
                "NatureTitle": "Cerebral and other intracranial hemorrhages without skull fracture",
                "EventGroup": "Fall",
                "BodyPartGroup": "Other / Multiple / Trunk",
                "NatureGroup": "Fracture",
                "split": "development",
            },
            {
                "ID": "3",
                "FinalNarrative": "An employee was compressed.",
                "EventTitle": "Compressed between running equipment and other object(s)",
                "Part_of_Body_Title": "Hand(s) and arm(s) n.e.c.",
                "NatureTitle": "Traumatic injuries or exposures unspecified",
                "EventGroup": "Other / Unspecified",
                "BodyPartGroup": "Arm",
                "NatureGroup": "Exposure / Environmental",
                "split": "held_out",
            },
            {
                "ID": "4",
                "FinalNarrative": "A vehicle collided with an object.",
                "EventTitle": "Collision with stationary object, nonroadway",
                "Part_of_Body_Title": "BODY SYSTEMS",
                "NatureTitle": "Sprains, strains, minor tears",
                "EventGroup": "Other / Unspecified",
                "BodyPartGroup": "Other / Multiple / Trunk",
                "NatureGroup": "Sprain / Strain / Tear",
                "split": "held_out",
            },
        ]
    )
    raw = pd.DataFrame(
        [
            {
                **row,
                "Event": event,
                "Part_of_Body": body,
                "Nature": nature,
            }
            for row, event, body, nature in zip(
                split_records.to_dict("records"),
                ["60", "4312", "654", "2723"],
                ["420", "127", "4819", "6"],
                ["1532", "1112", "100", "1442"],
            )
        ]
    )
    split_path = tmp_path / "splits.csv"
    raw_path = tmp_path / "raw.csv"
    split_records.to_csv(split_path, index=False)
    raw.to_csv(raw_path, index=False)

    development, held_out, audit_paths = prepare_grouped_existing_splits(
        split_path,
        raw_path,
        tmp_path / "processed",
    )

    assert development["ID"].tolist() == ["1", "2"]
    assert held_out["ID"].tolist() == ["3", "4"]
    assert development.loc[development["ID"].eq("1"), "EventGroup"].iloc[0] == "Exposure / Contact"
    assert development.loc[development["ID"].eq("2"), "BodyPartGroup"].iloc[0] == "Head / Face"
    assert held_out.loc[held_out["ID"].eq("3"), "NatureGroup"].iloc[0] == "Other / Traumatic"
    assert len(audit_paths) == 4
    assert set(pd.read_csv(split_path, dtype=str)["ID"]) == set(ids)
    assert (tmp_path / "processed" / "labels_grouped.json").exists()
    review = pd.read_csv(tmp_path / "processed" / "group_mapping_review.csv")
    assert review["ID"].tolist() == [4]
    assert review.loc[0, "Applied Label"] == "Other / Unspecified"
    assert review.loc[0, "Proposed Label"] == "Other / Unspecified"


def test_existing_split_outputs_require_explicit_overwrite(tmp_path):
    from safety_triage.data.prepare_experiment import prepare_grouped_existing_splits

    split_records = pd.DataFrame(
        [
            {
                "ID": "1",
                "FinalNarrative": "An employee fell.",
                "EventTitle": "Fall on same level due to slip or trip",
                "Part_of_Body_Title": "Back",
                "NatureTitle": "Fracture",
                "EventGroup": "Fall",
                "BodyPartGroup": "Back",
                "NatureGroup": "Fracture",
                "split": "development",
            }
        ]
    )
    raw = pd.DataFrame(
        [
            {
                **split_records.iloc[0].to_dict(),
                "Event": "411",
                "Part_of_Body": "320",
                "Nature": "130",
            }
        ]
    )
    split_path = tmp_path / "splits.csv"
    raw_path = tmp_path / "raw.csv"
    split_records.to_csv(split_path, index=False)
    raw.to_csv(raw_path, index=False)
    output_dir = tmp_path / "processed"

    prepare_grouped_existing_splits(split_path, raw_path, output_dir)
    try:
        prepare_grouped_existing_splits(split_path, raw_path, output_dir)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Expected existing grouped files to be protected.")

    prepare_grouped_existing_splits(split_path, raw_path, output_dir, overwrite=True)
