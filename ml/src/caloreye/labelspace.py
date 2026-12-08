import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    CLASS_OTHER_FOOD,
    SPLIT_CALIB,
    SPLIT_TEST_WEB,
    SPLIT_TRAIN,
    UNSEEN_HOLDOUT_PATH,
    UNSEEN_ROLE_CALIB,
    UNSEEN_ROLE_TEST,
    LabelClass,
    LabelSpace,
)
from caloreye.taxonomy import NOT_FOOD_NAME_ID, ClassRow, group_id_for_source

MODE_WIDE = "wide"
MODE_GROUPS = "groups"
MODE_OTHER = "other"
MODE_PILOT = "pilot"
UNSEEN_CLASS_ID = "unseen"
OTHER_FOOD_NAME_ID = "Makanan lain"
GROUP_NAME_SEPARATOR = " / "
PILOT_CLASS_SOURCE_IDS = ("6", "5", "39", "B1", "11", "1")
DISH_SOURCE_IDS = (
    "10",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
    "19",
    "2",
    "20",
    "21",
    "22",
    "23",
    "24",
    "25",
    "26",
    "27",
    "28",
    "29",
    "30",
    "31",
    "34",
    "35",
    "36",
    "37",
    "38",
    "40",
    "42",
    "44",
    "51",
    "52",
    "53",
    "55",
    "56",
    "57",
    "58",
    "59",
    "60",
    "61",
    "62",
    "63",
    "64",
    "65",
    "66",
    "67",
    "7",
    "72",
    "73",
    "74",
    "75",
    "76",
    "77",
    "79",
    "8",
    "80",
    "82",
    "84",
    "85",
    "86",
    "87",
    "88",
    "89",
    "9",
    "91",
    "95",
    "96",
    "97",
    "98",
    "99",
    "B10",
    "B11",
    "B12",
    "B13",
    "B17",
    "B18",
    "B20",
    "B21",
    "B25",
    "B3",
    "B4",
    "B5",
    "B59",
    "B6",
    "B7",
    "B8",
    "B86",
    "B9",
    "N13",
    "N19",
    "N21",
    "N23",
    "N28",
    "N3",
    "N36",
    "N38",
    "N40",
    "N44",
    "N58",
    "N61"
)
HEAD_SOURCE_IDS = PILOT_CLASS_SOURCE_IDS + DISH_SOURCE_IDS
HEAD_SOURCE_SET = frozenset(HEAD_SOURCE_IDS)
ADMIT_MIN_TRAIN = 100
ADMIT_MIN_HELDOUT = 30
ADMIT_MAX_HOST_SHARE = 0.5
FOOD101_HOST_SUFFIX = "ethz.ch"
HELDOUT_SPLITS = (SPLIT_CALIB, SPLIT_TEST_WEB)
FORCED_TEST_SOURCE_ID = "54"
DIGEST_BASE = 16
ROLE_MODULUS = 2
TEST_REMAINDER = 1
HOLDOUT_SCHEMA = {
    "source_id": pl.String,
    "name_id": pl.String,
    "role": pl.String
}

@dataclass(frozen=True)
class AdmissionFacts:
    train_count: int
    heldout_count: int
    heldout_food101_count: int
    heldout_max_host_share: float
    is_admitted: bool

def build_admission_facts(frame: pl.DataFrame) -> AdmissionFacts:
    train_count = frame.filter(pl.col("split") == SPLIT_TRAIN).height
    heldout = frame.filter(pl.col("split").is_in(HELDOUT_SPLITS))
    hosts = pl.col("host").fill_null("")
    is_food101 = hosts.str.ends_with(FOOD101_HOST_SUFFIX)
    heldout_food101_count = heldout.filter(is_food101).height
    heldout_web = heldout.filter(~is_food101)
    heldout_count = heldout_web.height
    max_host_share = 0.0

    if heldout_count > 0:
        host_counts = heldout_web.select(hosts.alias("host")).group_by("host").len()
        max_host_share = host_counts.get_column("len").max() / heldout_count

    is_admitted = (
        train_count >= ADMIT_MIN_TRAIN
        and heldout_count >= ADMIT_MIN_HELDOUT
        and max_host_share <= ADMIT_MAX_HOST_SHARE
    )

    return AdmissionFacts(
        train_count=train_count,
        heldout_count=heldout_count,
        heldout_food101_count=heldout_food101_count,
        heldout_max_host_share=max_host_share,
        is_admitted=is_admitted
    )

def compute_admission(instances: pl.DataFrame) -> dict[str, AdmissionFacts]:
    admission = {}

    for frame in instances.partition_by("class_id"):
        class_id = frame.get_column("class_id")[0]
        admission[class_id] = build_admission_facts(frame)

    return admission

def index_class_rows(class_rows: list[ClassRow]) -> dict[str, ClassRow]:
    rows_by_id = {}

    for class_row in class_rows:
        rows_by_id[class_row.source_id] = class_row

    return rows_by_id

def find_class_row(rows_by_id: dict[str, ClassRow], source_id: str) -> ClassRow:
    class_row = rows_by_id.get(source_id)

    if class_row is None:
        raise ValueError(f"expected source {source_id} in the class map, found none")

    return class_row

def is_class_admitted(class_id: str, is_static_admitted: bool, admission: dict) -> bool:
    if is_static_admitted:
        return True

    facts = admission.get(class_id)

    if facts is None:
        return False

    return facts.is_admitted

def make_dish_class(
        s2_index: int,
        class_row: ClassRow,
        admission: dict[str, AdmissionFacts]
    ) -> LabelClass:
    class_id = class_row.source_id
    is_admitted = is_class_admitted(class_id, class_row.admitted, admission)
    group_id = class_row.group_id or group_id_for_source(class_id)

    return LabelClass(
        s2_index=s2_index,
        class_id=class_id,
        name_id=class_row.name_id,
        admitted=is_admitted,
        group_id=group_id,
        web_only=is_admitted
    )

def make_not_food_class(s2_index: int, rows_by_id: dict[str, ClassRow]) -> LabelClass:
    name_id = NOT_FOOD_NAME_ID
    class_row = rows_by_id.get(CLASS_NOT_FOOD)

    if class_row is not None:
        name_id = class_row.name_id

    return LabelClass(
        s2_index=s2_index,
        class_id=CLASS_NOT_FOOD,
        name_id=name_id,
        admitted=False,
        group_id=CLASS_NOT_FOOD,
        web_only=False
    )

def make_pilot_classes(
        rows_by_id: dict[str, ClassRow],
        admission: dict[str, AdmissionFacts]
    ) -> list[LabelClass]:
    classes = []

    for source_id in PILOT_CLASS_SOURCE_IDS:
        class_row = find_class_row(rows_by_id, source_id)
        classes.append(make_dish_class(len(classes), class_row, admission))

    return classes

def read_heldout_class_ids(input_path: Path = UNSEEN_HOLDOUT_PATH) -> tuple[str, ...]:
    holdout = pl.read_csv(input_path, infer_schema=False)

    return tuple(holdout.get_column("source_id").to_list())

def finish_label_space(
        mode: str,
        classes: list[LabelClass],
        rows_by_id: dict[str, ClassRow],
        class_map_sha256: str,
        heldout_class_ids: tuple[str, ...] | None
    ) -> LabelSpace:
    heldout = heldout_class_ids

    if heldout is None:
        heldout = read_heldout_class_ids()

    not_food_index = len(classes)
    classes.append(make_not_food_class(not_food_index, rows_by_id))

    return LabelSpace(
        mode=mode,
        classes=tuple(classes),
        not_food_index=not_food_index,
        heldout_class_ids=tuple(heldout),
        class_map_sha256=class_map_sha256
    )

def build_wide_label_space(
        class_rows: list[ClassRow],
        admission: dict[str, AdmissionFacts],
        class_map_sha256: str,
        heldout_class_ids: tuple[str, ...] | None = None
    ) -> LabelSpace:
    rows_by_id = index_class_rows(class_rows)
    classes = make_pilot_classes(rows_by_id, admission)

    for source_id in DISH_SOURCE_IDS:
        class_row = find_class_row(rows_by_id, source_id)
        classes.append(make_dish_class(len(classes), class_row, admission))

    return finish_label_space(MODE_WIDE, classes, rows_by_id, class_map_sha256, heldout_class_ids)

def build_pilot_label_space(
        class_rows: list[ClassRow],
        class_map_sha256: str,
        heldout_class_ids: tuple[str, ...] | None = None
    ) -> LabelSpace:
    rows_by_id = index_class_rows(class_rows)
    classes = make_pilot_classes(rows_by_id, {})

    return finish_label_space(MODE_PILOT, classes, rows_by_id, class_map_sha256, heldout_class_ids)

def build_other_label_space(
        class_rows: list[ClassRow],
        class_map_sha256: str,
        heldout_class_ids: tuple[str, ...] | None = None
    ) -> LabelSpace:
    rows_by_id = index_class_rows(class_rows)
    classes = make_pilot_classes(rows_by_id, {})
    classes.append(
        LabelClass(
            s2_index=len(classes),
            class_id=CLASS_OTHER_FOOD,
            name_id=OTHER_FOOD_NAME_ID,
            admitted=False,
            group_id=CLASS_OTHER_FOOD,
            web_only=False
        )
    )

    return finish_label_space(MODE_OTHER, classes, rows_by_id, class_map_sha256, heldout_class_ids)

def collect_group_names(rows_by_id: dict[str, ClassRow]) -> dict[str, list[str]]:
    group_names = {}

    for source_id in DISH_SOURCE_IDS:
        class_row = find_class_row(rows_by_id, source_id)
        group_id = group_id_for_source(source_id)
        group_names.setdefault(group_id, []).append(class_row.name_id)

    return group_names

def build_groups_label_space(
        class_rows: list[ClassRow],
        admission: dict[str, AdmissionFacts],
        class_map_sha256: str,
        heldout_class_ids: tuple[str, ...] | None = None
    ) -> LabelSpace:
    rows_by_id = index_class_rows(class_rows)
    classes = make_pilot_classes(rows_by_id, admission)

    for group_id, names in collect_group_names(rows_by_id).items():
        is_admitted = is_class_admitted(group_id, False, admission)
        classes.append(
            LabelClass(
                s2_index=len(classes),
                class_id=group_id,
                name_id=GROUP_NAME_SEPARATOR.join(names),
                admitted=is_admitted,
                group_id=group_id,
                web_only=is_admitted
            )
        )

    return finish_label_space(MODE_GROUPS, classes, rows_by_id, class_map_sha256, heldout_class_ids)

def class_id_for_source(label_space: LabelSpace, source_id: str) -> str:
    if source_id in label_space.heldout_class_ids:
        return UNSEEN_CLASS_ID

    class_ids = {label_class.class_id for label_class in label_space.classes}

    if source_id in class_ids:
        return source_id

    if source_id not in HEAD_SOURCE_SET:
        return UNSEEN_CLASS_ID

    if label_space.mode == MODE_OTHER:
        return CLASS_OTHER_FOOD

    group_id = group_id_for_source(source_id)

    if label_space.mode == MODE_GROUPS and group_id in class_ids:
        return group_id

    return UNSEEN_CLASS_ID

def assign_unseen_role(source_id: str) -> str:
    if source_id == FORCED_TEST_SOURCE_ID:
        return UNSEEN_ROLE_TEST

    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()

    if int(digest, DIGEST_BASE) % ROLE_MODULUS == TEST_REMAINDER:
        return UNSEEN_ROLE_TEST

    return UNSEEN_ROLE_CALIB

def build_unseen_holdout(
        store_source_ids: list[str],
        head_ids: tuple[str, ...],
        class_rows: list[ClassRow]
    ) -> pl.DataFrame:
    rows_by_id = index_class_rows(class_rows)
    head_set = set(head_ids)
    source_ids = []
    name_ids = []
    roles = []

    for source_id in sorted(set(store_source_ids)):
        if source_id in head_set:
            continue

        class_row = rows_by_id.get(source_id)
        name_id = source_id

        if class_row is not None:
            name_id = class_row.name_id

        source_ids.append(source_id)
        name_ids.append(name_id)
        roles.append(assign_unseen_role(source_id))

    columns = {"source_id": source_ids, "name_id": name_ids, "role": roles}

    return pl.DataFrame(columns, schema=HOLDOUT_SCHEMA)

def write_unseen_holdout(output_path: Path, holdout: pl.DataFrame) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    holdout.write_csv(output_path)

def write_label_space(output_path: Path, label_space: LabelSpace) -> None:
    from caloreye.policy import label_space_to_json

    payload = label_space_to_json(label_space)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def read_label_space(input_path: Path) -> LabelSpace:
    from caloreye.policy import label_space_from_json

    payload = json.loads(input_path.read_text(encoding="utf-8"))

    return label_space_from_json(payload)
