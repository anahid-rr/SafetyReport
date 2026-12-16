"""Canonical mappings from OSHA source categories to the project label groups."""

import re
from dataclasses import dataclass
from typing import Literal

GroupDimension = Literal["EventGroup", "BodyPartGroup", "NatureGroup"]

OFFICIAL_LABELS = {
    "EventGroup": (
        "Caught / Caught-between",
        "Exposure / Contact",
        "Fall",
        "Other / Unspecified",
        "Overexertion / Bodily Motion",
        "Struck",
    ),
    "BodyPartGroup": (
        "Arm",
        "Back",
        "Foot / Ankle",
        "Hand / Wrist",
        "Head / Face",
        "Leg / Hip",
        "Neck",
        "Other / Multiple / Trunk",
        "Shoulder",
    ),
    "NatureGroup": (
        "Amputation / Avulsion",
        "Burn / Corrosion",
        "Cut / Laceration / Puncture",
        "Exposure / Environmental",
        "Fracture",
        "Other / Traumatic",
        "Sprain / Strain / Tear",
    ),
}


@dataclass(frozen=True)
class GroupMapping:
    label: str
    reason: str
    confidence: Literal["High", "Medium", "Low"]
    requires_review: bool = False


def normalize_source_title(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


def normalize_source_code(value: object) -> str:
    text = str(value or "").strip()
    if not text or text.casefold() in {"nan", "none"}:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        text = text[: text.index(".")]
    return text.lstrip("0") or "0"


def _legacy_body_group(text: str) -> str:
    if any(part in text for part in ("head", "brain", "face")):
        return "Head / Face"
    if "neck" in text:
        return "Neck"
    if "shoulder" in text:
        return "Shoulder"
    if any(part in text for part in ("arm", "elbow", "forearm")):
        return "Arm"
    if any(part in text for part in ("hand", "finger", "wrist", "thumb")):
        return "Hand / Wrist"
    if any(part in text for part in ("back", "lumbar", "spine")):
        return "Back"
    if any(part in text for part in ("leg", "knee", "thigh", "hip")):
        return "Leg / Hip"
    if any(part in text for part in ("foot", "ankle", "toe")):
        return "Foot / Ankle"
    return "Other / Multiple / Trunk"


def _legacy_nature_group(text: str) -> str:
    if "fracture" in text:
        return "Fracture"
    if any(part in text for part in ("amputation", "avulsion", "enucleation")):
        return "Amputation / Avulsion"
    if any(part in text for part in ("cut", "laceration", "puncture")):
        return "Cut / Laceration / Puncture"
    if any(part in text for part in ("burn", "corrosion")):
        return "Burn / Corrosion"
    if any(part in text for part in ("sprain", "strain", "tear")):
        return "Sprain / Strain / Tear"
    if any(part in text for part in ("poison", "asphyxi", "heat", "exposure")):
        return "Exposure / Environmental"
    return "Other / Traumatic"


def _legacy_event_group(text: str) -> str:
    if "struck" in text:
        return "Struck"
    if "fall" in text:
        return "Fall"
    if any(part in text for part in ("caught", "wedged", "entang")):
        return "Caught / Caught-between"
    if any(part in text for part in ("overexertion", "bodily motion")):
        return "Overexertion / Bodily Motion"
    if any(part in text for part in ("exposure", "electric", "harmful substance")):
        return "Exposure / Contact"
    if "transport" in text:
        return "Transportation"
    return "Other / Unspecified"


_BODY_CODE_GROUPS = {
    "Head / Face": {
        "10", "18", "111", "112", "113", "120", "122", "123", "125", "127", "1248",
    },
    "Neck": {"21"},
    "Shoulder": {"41"},
    "Arm": {"420", "421", "422", "423", "428"},
    "Hand / Wrist": {"43", "440", "441", "4421", "4422", "4428", "4429", "448", "482"},
    "Back": {"320", "321", "322", "323", "324"},
    "Leg / Hip": {"51", "520", "521", "522", "523", "5281", "5869"},
    "Foot / Ankle": {"53", "540", "541", "542", "548", "583"},
}
_BODY_OTHER_CODES = {
    "6", "30", "38", "40", "50", "80", "811", "812", "813", "821", "832",
    "833", "834", "849", "882", "883", "899", "990", "310", "3112", "3118",
    "318", "330", "3329", "3342", "3411", "4819", "4839", "489", "5820",
    "5829", "5850", "5859",
}

_BODY_GROUP_PATTERNS = {
    "Head / Face": re.compile(
        r"\b(?:head|brain|face|facial|jaw|chin|ears?|scalp|eyes?|nose|mouth|"
        r"skull|forehead|temples?)\b"
    ),
    "Neck": re.compile(r"\bneck\b"),
    "Shoulder": re.compile(r"\b(?:shoulders?|clavicles?|scapulae?)\b"),
    "Arm": re.compile(r"\b(?:arms?|elbows?|forearms?)\b"),
    "Hand / Wrist": re.compile(r"\b(?:hands?|fingers?|wrists?|thumbs?)\b"),
    "Back": re.compile(r"\b(?:backs?|lumbar|spines?)\b"),
    "Leg / Hip": re.compile(r"\b(?:legs?|knees?|thighs?|hips?)\b"),
    "Foot / Ankle": re.compile(r"\b(?:feet|foot|ankles?|toes?)\b"),
}
_BODY_OTHER_MARKERS = re.compile(
    r"\b(?:trunk|chest|abdomen|ribs?|extremities|body systems?|digestive|"
    r"pelvis|kidneys?)\b|multiple body parts|part of body unspecified"
)

_EVENT_REVIEW_CODES = {
    "119": "Intentional violence is unspecified and source narratives show different mechanisms.",
    "2244": "The source category combines a fall and a contact incident.",
    "2614": "Vehicle-collision source categories do not identify one consistent worker event.",
    "2710": "Vehicle-collision source categories do not identify one consistent worker event.",
    "2711": "Vehicle-collision source categories do not identify one consistent worker event.",
    "2714": "Vehicle-collision source categories do not identify one consistent worker event.",
    "2723": "Collision with a stationary object does not identify whether the worker fell, was struck, or was caught.",
    "2731": "Vehicle overturns are outside the allowed event groups and narratives vary in injury mechanism.",
    "2732": "The source category combines falling or jumping and being struck by a vehicle.",
    "2736": "The source category describes a vehicle leaving its surface; narratives vary in the injury mechanism.",
    "2739": "Nonroadway noncollision incidents are too broad to assign one listed event group.",
}
_NATURE_REVIEW_CODES = {
    "1827": "The source category combines severe wounds/internal injuries and electrocution.",
    "1843": "The source category combines soft-tissue injuries and effects of electrical current.",
}


def map_body_category(title: object, source_code: object = None) -> GroupMapping:
    text = normalize_source_title(title)
    code = normalize_source_code(source_code)
    if code in _BODY_OTHER_CODES:
        return GroupMapping(
            "Other / Multiple / Trunk",
            "The source code identifies trunk, multiple, body-system, or unspecified regions.",
            "High",
        )
    for label, codes in _BODY_CODE_GROUPS.items():
        if code in codes:
            return GroupMapping(label, "The source code identifies this body-region group.", "High")
    if _BODY_OTHER_MARKERS.search(text):
        return GroupMapping(
            "Other / Multiple / Trunk",
            "The title identifies trunk, multiple regions, body systems, or no specified body part.",
            "High",
        )
    matches = [
        label for label, pattern in _BODY_GROUP_PATTERNS.items() if pattern.search(text)
    ]
    if len(matches) == 1:
        return GroupMapping(matches[0], "The title identifies one canonical body-region group.", "High")
    if len(matches) > 1:
        return GroupMapping(
            "Other / Multiple / Trunk",
            "The title spans more than one canonical body-region group.",
            "High",
        )
    return GroupMapping(
        "Other / Multiple / Trunk",
        "No more specific canonical body-region group is supported by the source title.",
        "Low",
        requires_review=True,
    )


def map_nature_category(title: object, source_code: object = None) -> GroupMapping:
    text = normalize_source_title(title)
    code = normalize_source_code(source_code)
    if code in _NATURE_REVIEW_CODES:
        return GroupMapping(
            "Other / Traumatic",
            _NATURE_REVIEW_CODES[code],
            "Low",
            requires_review=True,
        )
    if text == "traumatic injuries or exposures unspecified":
        return GroupMapping(
            "Other / Traumatic",
            "The source category explicitly leaves the injury nature unspecified.",
            "High",
        )
    if "fracture" in text and "without skull fracture" not in text:
        return GroupMapping("Fracture", "The source title explicitly identifies a fracture.", "High")
    if any(term in text for term in ("amputation", "avulsion", "enucleation")):
        return GroupMapping(
            "Amputation / Avulsion",
            "The source title explicitly identifies amputation, avulsion, or enucleation.",
            "High",
        )
    if re.search(r"\b(?:cuts?|lacerations?|punctures?)\b", text):
        return GroupMapping(
            "Cut / Laceration / Puncture",
            "The source title explicitly identifies a cut, laceration, or puncture.",
            "High",
        )
    if any(term in text for term in ("burn", "corrosion")):
        return GroupMapping(
            "Burn / Corrosion",
            "The source title explicitly identifies a burn or corrosion.",
            "High",
        )
    if any(term in text for term in ("sprain", "strain", "tear")):
        return GroupMapping(
            "Sprain / Strain / Tear",
            "The source title explicitly identifies a sprain, strain, or tear.",
            "High",
        )
    if any(
        term in text
        for term in (
            "poison",
            "toxic",
            "allergenic",
            "allergen",
            "asphyxi",
            "heat",
            "cold",
            "frostbite",
            "exposure",
            "electrocution",
            "electric shock",
            "electrical current",
            "electrical injur",
            "anaphyl",
            "caisson",
            "divers' palsy",
        )
    ):
        return GroupMapping(
            "Exposure / Environmental",
            "The source title identifies an environmental, toxic, electrical, or exposure effect.",
            "High",
        )
    return GroupMapping(
        "Other / Traumatic",
        "The source title does not identify one of the more specific allowed nature groups.",
        "Medium",
    )


def map_event_category(title: object, source_code: object = None) -> GroupMapping:
    text = normalize_source_title(title)
    code = normalize_source_code(source_code)
    if code in _EVENT_REVIEW_CODES:
        return GroupMapping(
            "Other / Unspecified",
            _EVENT_REVIEW_CODES[code],
            "Low",
            requires_review=True,
        )
    if text in {"event or exposure unspecified", "event or exposure unspecified."}:
        return GroupMapping(
            "Other / Unspecified",
            "The source category explicitly leaves the event or exposure unspecified.",
            "High",
        )
    if (
        "struck" in text
        or re.search(r"\b(?:hitting|kicking|beating|shooting|gored|rammed)\b", text)
        or "walked or ran into" in text
        or "ran into stationary object" in text
    ):
        return GroupMapping("Struck", "The source title identifies a direct strike or impact.", "High")
    if any(
        term in text
        for term in ("caught", "wedged", "entang", "compressed between", "collapse, engulfment")
    ):
        return GroupMapping(
            "Caught / Caught-between",
            "The source title identifies trapping, compression, entanglement, collapse, or engulfment.",
            "High",
        )
    if "fall" in text or "slip, trip, stumble while stepping between levels" in text:
        return GroupMapping(
            "Fall",
            "The source title identifies a fall, slip, trip, or step between levels.",
            "High",
        )
    if code.startswith("4"):
        return GroupMapping("Fall", "The source code is in the falls event family.", "High")
    if code.startswith("5") or code in {"60", "61", "62"}:
        return GroupMapping(
            "Exposure / Contact",
            "The source code is in the exposure or contact event family.",
            "High",
        )
    if code in {"320", "324", "325", "326", "327"}:
        return GroupMapping(
            "Exposure / Contact",
            "The source code identifies a fire or ignition event.",
            "High",
        )
    if code.startswith("7") or code == "78":
        return GroupMapping(
            "Overexertion / Bodily Motion",
            "The source code is in the bodily-motion or overexertion event family.",
            "High",
        )
    if any(
        term in text
        for term in (
            "exposure",
            "electric",
            "harmful substance",
            "bite",
            "sting",
            "contact",
            "ingestion",
            "inhalation",
            "fire",
        )
    ):
        return GroupMapping(
            "Exposure / Contact",
            "The source title identifies contact, a bite/sting, fire, or exposure.",
            "High",
        )
    if code.startswith(("64", "65")) or code in {"663", "6650", "6652", "6653"}:
        return GroupMapping("Struck", "The source code identifies a struck-by or struck-against event.", "High")
    if code in {"639", "653", "654", "662", "664"}:
        return GroupMapping(
            "Caught / Caught-between",
            "The source code identifies entanglement, compression, or engulfment.",
            "High",
        )
    if code.startswith("66"):
        return GroupMapping(
            "Exposure / Contact",
            "The source code identifies contact with an object or equipment without an explicit strike.",
            "Medium",
        )
    return GroupMapping(
        "Other / Unspecified",
        "The source category does not support one of the listed event groups.",
        "Medium",
    )


def group_body(title: object, source_code: object = None) -> str:
    mapping = map_body_category(title, source_code)
    if mapping.requires_review:
        return legacy_group_body(title)
    return mapping.label


def group_nature(title: object, source_code: object = None) -> str:
    mapping = map_nature_category(title, source_code)
    if mapping.requires_review:
        return legacy_group_nature(title)
    return mapping.label


def group_event(title: object, source_code: object = None) -> str:
    mapping = map_event_category(title, source_code)
    if mapping.requires_review:
        return legacy_group_event(title)
    return mapping.label


def legacy_group_body(title: object) -> str:
    return _legacy_body_group(normalize_source_title(title))


def legacy_group_nature(title: object) -> str:
    return _legacy_nature_group(normalize_source_title(title))


def legacy_group_event(title: object) -> str:
    return _legacy_event_group(normalize_source_title(title))


def mapping_for_dimension(
    dimension: GroupDimension,
    title: object,
    source_code: object = None,
) -> GroupMapping:
    mappers = {
        "EventGroup": map_event_category,
        "BodyPartGroup": map_body_category,
        "NatureGroup": map_nature_category,
    }
    return mappers[dimension](title, source_code)
