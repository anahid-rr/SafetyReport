from safety_triage.group_labels import (
    OFFICIAL_LABELS,
    group_body,
    group_event,
    group_nature,
    map_event_category,
    map_nature_category,
)


def test_body_groups_keep_specific_unspecified_regions_and_group_multiple_regions():
    assert group_body("Arm(s) unspecified", "420") == "Arm"
    assert group_body("Jaw, chin", "127") == "Head / Face"
    assert group_body("Scalp", "112") == "Head / Face"
    assert group_body("Multiple regions of the head", "18") == "Head / Face"
    assert group_body("Head and extremities", "813") == "Other / Multiple / Trunk"
    assert group_body("Hand(s) and arm(s) n.e.c.", "4819") == "Other / Multiple / Trunk"


def test_nature_rules_avoid_substring_false_positives_and_capture_exposures():
    assert group_nature("Electrocution, electric shock", "1532") == "Exposure / Environmental"
    assert group_nature("Electrical burns and electrocution", "1538") == "Burn / Corrosion"
    assert (
        group_nature(
            "Cerebral and other intracranial hemorrhages without skull fracture",
            "1112",
        )
        == "Other / Traumatic"
    )
    assert (
        group_nature("Traumatic injuries or exposures unspecified", "100")
        == "Other / Traumatic"
    )
    assert group_nature("Frostbite", "1711") == "Exposure / Environmental"
    assert group_nature("Anaphylactic shock, anaphylaxis", "162") == "Exposure / Environmental"


def test_event_categories_map_by_mechanism_and_flag_composite_categories():
    assert group_event("Contact incidents unspecified", "60") == "Exposure / Contact"
    assert group_event("Non-venomous animal bites except bugs", "6213") == "Exposure / Contact"
    assert group_event("Gored, rammed by animal", "6221") == "Struck"
    assert group_event("Walking, without other incident", "736") == "Overexertion / Bodily Motion"
    assert group_event("Contact with cold objects or substances", "534") == "Exposure / Contact"
    assert group_event("Compressed between running equipment and other objects", "654") == "Caught / Caught-between"
    assert group_event("Struck by falling object", "6439") == "Struck"
    assert group_event("Event or exposure unspecified", "990") == "Other / Unspecified"

    mapping = map_event_category("Collision with stationary object, nonroadway", "2723")
    assert mapping.label == "Other / Unspecified"
    assert mapping.requires_review


def test_mixed_nature_categories_are_flagged_and_all_outputs_are_canonical():
    mapping = map_nature_category(
        "Severe wounds, internal injuries and electrocution, electric shock",
        "1827",
    )
    assert mapping.label == "Other / Traumatic"
    assert mapping.requires_review

    for label in (
        group_event("Fire, small-scale", "325"),
        group_body("Part of body unspecified", "990"),
        group_nature("Fractures", "124"),
    ):
        assert any(label in allowed for allowed in OFFICIAL_LABELS.values())
