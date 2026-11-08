from safety_triage.data.prepare_sample import (
    group_body,
    group_event,
    group_nature,
)


def test_broad_category_grouping():
    assert group_body("Right index finger") == "Hand / Wrist"
    assert group_body("Lumbar region") == "Back"
    assert group_nature("Fracture of left leg") == "Fracture"
    assert group_nature("Burns and corrosions") == "Burn / Corrosion"
    assert group_event("Fall on same level due to slip or trip") == "Fall"
    assert group_event("Struck by falling object") == "Struck"
