from dataclasses import dataclass, field
from pathlib import Path

from caloreye.paths import REPO_ROOT_DIR

CONTRACTS_DIR = REPO_ROOT_DIR / "ml" / "contracts"
FROZEN_REGISTRY_PATH = CONTRACTS_DIR / "frozen_sets.json"
UNSEEN_HOLDOUT_PATH = CONTRACTS_DIR / "unseen_holdout.csv"
POLICY_GOLDENS_PATH = CONTRACTS_DIR / "goldens" / "policy_v1.json"

SPLIT_TRAIN = "train"
SPLIT_CALIB = "calib"
SPLIT_VAL = "val"
SPLIT_TEST_WEB = "test_web"
SPLIT_TEST_OWN = "test_own"
SPLIT_QUARANTINE = "quarantine"
SPLIT_NAMES = (
    SPLIT_TRAIN,
    SPLIT_CALIB,
    SPLIT_VAL,
    SPLIT_TEST_WEB,
    SPLIT_TEST_OWN,
    SPLIT_QUARANTINE
)
EVAL_BUCKET_COUNT = 10
EVAL_BUCKETS = {
    SPLIT_VAL: (0, 1, 2),
    SPLIT_CALIB: (3, 4, 5),
    SPLIT_TEST_WEB: (6, 7, 8, 9)
}
NEW_GROUP_EVAL_PERCENT = 15
GROUP_HASH_HEX_DIGITS = 8

ORIGIN_WHOLE = "whole"
ORIGIN_GT_BOX = "gt_box"
ORIGIN_PRED_BOX = "pred_box"
ORIGIN_PRED_UNMATCHED = "pred_unmatched"
ORIGIN_NOT_FOOD = "bukan_makanan"
ORIGIN_REAL_NONFOOD = "real_nonfood"
CROP_ORIGINS = (
    ORIGIN_WHOLE,
    ORIGIN_GT_BOX,
    ORIGIN_PRED_BOX,
    ORIGIN_PRED_UNMATCHED,
    ORIGIN_NOT_FOOD,
    ORIGIN_REAL_NONFOOD
)
PRED_MATCH_IOU = 0.5
PRED_UNMATCHED_MAX_OVERLAP = 0.2

LABEL_SOURCE_QUERY = "query"
LABEL_SOURCE_TEACHER = "teacher"
LABEL_SOURCE_HUMAN = "human"
LABEL_SOURCES = (LABEL_SOURCE_QUERY, LABEL_SOURCE_TEACHER, LABEL_SOURCE_HUMAN)

CLASS_NOT_FOOD = "bukan_makanan"
CLASS_OTHER_FOOD = "other_food"
CLASS_UNUSABLE = "unusable"

UNSEEN_ROLE_CALIB = "calib"
UNSEEN_ROLE_TEST = "test"

STATE_PREFILL = "prefill"
STATE_CONFIRM = "confirm"
STATE_SEARCH = "search"
STATE_HIDE = "hide"
DECISION_STATES = (STATE_PREFILL, STATE_CONFIRM, STATE_SEARCH, STATE_HIDE)

ITEM_NAMED_RIGHT = "found_named_right"
ITEM_NAMED_WRONG = "found_named_wrong"
ITEM_CONFIRM_RIGHT = "found_confirm_right_in_chips"
ITEM_CONFIRM_WRONG = "found_confirm_wrong"
ITEM_SEARCH = "found_search"
ITEM_HIDDEN = "hidden"
ITEM_MISSED = "missed"
ITEM_STATES = (
    ITEM_NAMED_RIGHT,
    ITEM_NAMED_WRONG,
    ITEM_CONFIRM_RIGHT,
    ITEM_CONFIRM_WRONG,
    ITEM_SEARCH,
    ITEM_HIDDEN,
    ITEM_MISSED
)
PREDICTION_FP_SHOWN = "fp_shown"
PREDICTION_FP_HIDDEN = "fp_hidden"

GATE_PASS = "pass"
GATE_FAIL = "fail"
GATE_HARNESS_READY = "harness_ready"
GATE_NOT_APPLICABLE = "not_applicable"
GATE_STATUSES = (GATE_PASS, GATE_FAIL, GATE_HARNESS_READY, GATE_NOT_APPLICABLE)
EVIDENCE_REAL = "real"
EVIDENCE_WEB_PROXY = "web_proxy"

FROZEN_LEGACY_S1_VAL = "legacy_s1_val_v2"
FROZEN_LEGACY_S2_VAL = "legacy_s2_val_v2"
FROZEN_SPLITS = "splits_v2"
FROZEN_S1_VAL = "s1_val"
FROZEN_S1_CALIB = "s1_calib"
FROZEN_S1_TEST_WEB = "s1_test_web"
FROZEN_S2_VAL = "s2_val"
FROZEN_S2_CALIB = "s2_calib"
FROZEN_S2_TEST_WEB = "s2_test_web"
FROZEN_UNSEEN_CALIB = "unseen_calib"
FROZEN_UNSEEN_TEST = "unseen_test"
FROZEN_NONFOOD_CALIB = "nonfood_calib"
FROZEN_NONFOOD_TEST = "nonfood_test"
FROZEN_SET_NAMES = (
    FROZEN_LEGACY_S1_VAL,
    FROZEN_LEGACY_S2_VAL,
    FROZEN_SPLITS,
    FROZEN_S1_VAL,
    FROZEN_S1_CALIB,
    FROZEN_S1_TEST_WEB,
    FROZEN_S2_VAL,
    FROZEN_S2_CALIB,
    FROZEN_S2_TEST_WEB,
    FROZEN_UNSEEN_CALIB,
    FROZEN_UNSEEN_TEST,
    FROZEN_NONFOOD_CALIB,
    FROZEN_NONFOOD_TEST
)

EVAL_SCHEMA_VERSION = 2
RUN_SCHEMA_VERSION = 2
POLICY_SCHEMA_VERSION = 2
LABEL_SPACE_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION = 2
MAX_ITEMS = 12
CONFIDENCE_LEVEL = 0.95
PREFILL_PRECISION_TARGET = 0.90
HIDE_PRECISION_TARGET = 0.95
CHIPS_TRUTH_TARGET = 0.95
UNSEEN_SHARE_GRID = (0.1, 0.2, 0.3)
REPORT_UNKNOWN_SHARES = (0.1, 0.2, 0.3, 0.5)
LABEL_SPACE_MODES = ("wide", "groups", "other", "pilot")

@dataclass(frozen=True)
class LabelClass:
    s2_index: int
    class_id: str
    name_id: str
    admitted: bool
    group_id: str
    web_only: bool

@dataclass(frozen=True)
class LabelSpace:
    mode: str
    classes: tuple[LabelClass, ...]
    not_food_index: int
    heldout_class_ids: tuple[str, ...]
    class_map_sha256: str

@dataclass(frozen=True)
class Decision:
    state: str
    class_id: str | None
    chips: tuple[str, ...]
    confidence: float

@dataclass(frozen=True)
class Policy:
    temperature: float
    tau_item_low: float
    tau_item: float
    tau_nf: float
    tau_dish: float | None
    tau_group: float
    max_items: int = MAX_ITEMS
    fitted_on: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    prior: dict = field(default_factory=dict)

@dataclass(frozen=True)
class GateResult:
    gate_id: str
    metric: str
    value: float | None
    ci95: tuple[float, float] | None
    threshold: str
    slice_name: str
    label_source: str
    evidence_level: str
    status: str
    note: str

def frozen_dir(data_root: Path) -> Path:
    return data_root / "datasets" / "frozen"
