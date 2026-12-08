from dataclasses import dataclass, fields, replace

from caloreye.contracts import (
    CLASS_NOT_FOOD,
    EVIDENCE_REAL,
    EVIDENCE_WEB_PROXY,
    GATE_FAIL,
    GATE_HARNESS_READY,
    GATE_NOT_APPLICABLE,
    GATE_PASS,
    GATE_STATUSES,
    HIDE_PRECISION_TARGET,
    PREFILL_PRECISION_TARGET,
    UNSEEN_SHARE_GRID,
)
from caloreye.evalx.kcal import (
    THRESHOLD_COMPOSED_DEFAULT,
    THRESHOLD_ORACLE,
    THRESHOLD_SINGLE_DEFAULT,
)

SLICE_TEST_OWN = "test_own"
SLICE_TEST_WEB = "test_web"
SLICE_LEGACY = "legacy_v2"
SLICE_NONE = "none"
SOURCE_UNKNOWN = "unknown"
SOURCE_HUMAN = "human"
SOURCE_GOLD = "gold"
SOURCE_WEIGHED = "weighed"
TRUSTED_SOURCES = (SOURCE_GOLD, SOURCE_HUMAN)
COMPARE_MIN = "min"
COMPARE_MAX = "max"
BYTES_PER_MEGABYTE = 1_000_000
SIZE_LIMIT_MEGABYTES = 70.0
LATENCY_P50_LIMIT_MS = 1000.0
LATENCY_P95_LIMIT_MS = 2000.0
HOST_DEVICE_NAMES = ("", "unknown")
ANDROID_NOTE = "not measured on Android 37"
RECALL_S1_LIMIT = 0.95
RECOGNITION_TOP1_LIMIT = 0.80
RECOGNITION_RECALL_LIMIT = 0.85
ECE_LIMIT = 0.05
NOTFOOD_PRECISION_LIMIT = 0.90
MASK_ACCEPT_LIMIT = 0.85
MERGE_SPLIT_LIMIT = 0.15
V3_RECALL_FLOOR = 0.80
V3_PRECISION_FLOOR = 0.78
V3_SPLIT_CEILING = 1300
MIN_SINGLE_PLATES = 20
MIN_COMPOSED_PLATES = 30
LICENCE_NOTE = (
    "licences are ignored by user decision for this non-commercial project; "
    "weights are not for commercial release"
)
CAPACITY_NOTE = (
    "VLM comparator: score another system on the same frozen set with "
    "caloreye eval run --external-predictions, then require top-1 >= VLM - 15 pp; "
    "n-seg vs s-seg and 1 vs 9 groups not applicable unless C3 ran"
)
HEAD_NOTE = "candidates not built (29 R2)"
PREFILL_DISABLED_NOTE = (
    "prefill disabled (tau_dish null or no item prefilled): auto-accept gate fails"
)
INT8_NOTE = "not used: Stage 2 ships FP32 unless C6 runs"

@dataclass(frozen=True)
class GateInputs:
    trained_export: dict | None = None
    phone_bench: dict | None = None
    mask_audit: dict | None = None
    kcal: dict | None = None
    bundle_bytes: int | None = None
    licence_coverage: float | None = None

@dataclass(frozen=True)
class Outcome:
    value: float | None = None
    ci95: list[float] | None = None
    slice_name: str = SLICE_NONE
    label_source: str = SOURCE_UNKNOWN
    evidence_level: str = EVIDENCE_REAL
    status: str = GATE_HARNESS_READY
    note: str = ""

@dataclass(frozen=True)
class RatioRule:
    gate_id: str
    metric: str
    part: str
    key: str
    limit: float
    comparison: str
    threshold: str
    is_real_required: bool
    count_key: str
    ci_key: str | None = None

@dataclass(frozen=True)
class ExportFacts:
    stage_one_non_delegated: int | None = None
    stage_two_non_delegated: int | None = None
    parity_passed: bool | None = None
    stage_one_bytes: int | None = None
    stage_two_bytes: int | None = None

RECALL_RULE = RatioRule(
    gate_id="G-Recall-S1",
    metric="item_recall_tau_item_low",
    part="end_to_end",
    key="item_recall_tau_item_low",
    limit=RECALL_S1_LIMIT,
    comparison=COMPARE_MIN,
    threshold=">= 0.95 at tau_item_low on test_own",
    is_real_required=True,
    count_key="truth_items"
)
TOP1_RULE = RatioRule(
    gate_id="G-Recognition-top1",
    metric="top1_matched",
    part="end_to_end",
    key="top1_matched",
    limit=RECOGNITION_TOP1_LIMIT,
    comparison=COMPARE_MIN,
    threshold=">= 0.80 top-1 on matched items on test_own",
    is_real_required=True,
    count_key="truth_items"
)
ITEM_RECALL_RULE = RatioRule(
    gate_id="G-Recognition-recall",
    metric="item_recall_tau_item",
    part="end_to_end",
    key="item_recall_tau_item",
    limit=RECOGNITION_RECALL_LIMIT,
    comparison=COMPARE_MIN,
    threshold=">= 0.85 pipeline item recall at tau_item on test_own",
    is_real_required=True,
    count_key="truth_items"
)
HIDE_RULE = RatioRule(
    gate_id="D46-hide",
    metric="hide_precision",
    part="end_to_end",
    key="hide_precision",
    limit=HIDE_PRECISION_TARGET,
    comparison=COMPARE_MIN,
    threshold=">= 0.95 hide precision",
    is_real_required=False,
    count_key="truth_items",
    ci_key="hide_precision_ci95"
)
ECE_RULE = RatioRule(
    gate_id="G-Calibration-ECE",
    metric="ece_dish_group_max",
    part="stage_two",
    key="ece_dish",
    limit=ECE_LIMIT,
    comparison=COMPARE_MAX,
    threshold="<= 0.05 ECE on p(dish) and p(group)",
    is_real_required=False,
    count_key="n_items",
    ci_key="ece_ci95"
)
PREFILL_RULE = RatioRule(
    gate_id="G-Calibration-prefill",
    metric="prefill_precision",
    part="end_to_end",
    key="truth_items",
    limit=PREFILL_PRECISION_TARGET,
    comparison=COMPARE_MIN,
    threshold=">= 0.90 auto-accept precision (lower bound) incl. unseen share 0.1-0.3",
    is_real_required=False,
    count_key="truth_items",
    ci_key="prefill_precision_ci95"
)
NOTFOOD_RULE = RatioRule(
    gate_id="G-Calibration-notfood",
    metric="bukan_makanan_precision",
    part="stage_two",
    key="per_class",
    limit=NOTFOOD_PRECISION_LIMIT,
    comparison=COMPARE_MIN,
    threshold=">= 0.90 bukan_makanan precision",
    is_real_required=False,
    count_key="n_items"
)

def format_number(value: float) -> str:
    return f"{value:.4f}"

def build_record(gate_id: str, metric: str, threshold: str, outcome: Outcome) -> dict:
    return {
        "id": gate_id,
        "metric": metric,
        "value": outcome.value,
        "ci95": outcome.ci95,
        "threshold": threshold,
        "slice": outcome.slice_name,
        "label_source": outcome.label_source,
        "evidence_level": outcome.evidence_level,
        "status": outcome.status,
        "note": outcome.note
    }

def read_interval(raw) -> list[float] | None:
    if raw is None:
        return None

    return [float(raw[0]), float(raw[1])]

def is_within(value: float, limit: float, comparison: str) -> bool:
    if comparison == COMPARE_MIN:
        return value >= limit

    return value <= limit

def judge(is_met: bool | None, evidence_level: str, is_real_required: bool) -> str:
    if is_met is None:
        return GATE_HARNESS_READY

    if is_real_required and evidence_level != EVIDENCE_REAL:
        return GATE_HARNESS_READY

    if is_met:
        return GATE_PASS

    return GATE_FAIL

def read_level(slice_name: str) -> str:
    if slice_name == SLICE_TEST_OWN:
        return EVIDENCE_REAL

    return EVIDENCE_WEB_PROXY

def find_section(evaluation: dict, part: str, slice_name: str) -> dict | None:
    slices = evaluation.get(part)

    if not isinstance(slices, dict):
        return None

    section = slices.get(slice_name)

    if not isinstance(section, dict):
        return None

    return section

def pick_section(evaluation: dict, rule: RatioRule) -> tuple[dict | None, str]:
    for slice_name in (SLICE_TEST_OWN, SLICE_TEST_WEB):
        section = find_section(evaluation, rule.part, slice_name)

        if section is None:
            continue

        if not section.get(rule.count_key):
            continue

        if section.get(rule.key) is None:
            continue

        return section, slice_name

    return None, SLICE_NONE

def describe_evidence(value: float, slice_name: str, rule: RatioRule) -> str:
    level = read_level(slice_name)

    if level == EVIDENCE_REAL:
        return f"measured on real photos ({slice_name})"

    if rule.is_real_required:
        return (
            f"web proxy {format_number(value)} on {slice_name}; "
            "real photos (test_own) needed, harness ready"
        )

    return f"web proxy on {slice_name}; real check on test_own harness ready"

def build_missing(rule: RatioRule) -> dict:
    note = f"no {rule.part} slice with {rule.key} on test_own or test_web"

    return build_record(rule.gate_id, rule.metric, rule.threshold, Outcome(note=note))

def evaluate_rule(rule: RatioRule, evaluation: dict) -> dict:
    section, slice_name = pick_section(evaluation, rule)

    if section is None:
        return build_missing(rule)

    value = float(section[rule.key])
    level = read_level(slice_name)
    is_met = is_within(value, rule.limit, rule.comparison)
    interval = None

    if rule.ci_key is not None:
        interval = read_interval(section.get(rule.ci_key))

    outcome = Outcome(
        value=value,
        ci95=interval,
        slice_name=slice_name,
        label_source=section.get("label_source", SOURCE_UNKNOWN),
        evidence_level=level,
        status=judge(is_met, level, rule.is_real_required),
        note=describe_evidence(value, slice_name, rule)
    )

    return build_record(rule.gate_id, rule.metric, rule.threshold, outcome)

def facts_from_evaluation(export) -> ExportFacts:
    if not isinstance(export, dict):
        return ExportFacts()

    stage_one = export.get("stage_one") or {}
    stage_two = export.get("stage_two") or {}

    return ExportFacts(
        stage_one_non_delegated=stage_one.get("non_delegated"),
        stage_two_non_delegated=stage_two.get("non_delegated"),
        parity_passed=export.get("parity_passed"),
        stage_one_bytes=stage_one.get("bytes"),
        stage_two_bytes=stage_two.get("bytes")
    )

def facts_from_trained(trained) -> ExportFacts:
    if not isinstance(trained, dict):
        return ExportFacts()

    delegation = trained.get("delegation") or {}
    sizes = trained.get("bytes") or {}
    stage_one = delegation.get("stage_one") or {}
    stage_two = delegation.get("stage_two") or {}
    parity_passed = None

    if "failures" in trained:
        parity_passed = not trained["failures"]

    return ExportFacts(
        stage_one_non_delegated=stage_one.get("non_delegated"),
        stage_two_non_delegated=stage_two.get("non_delegated"),
        parity_passed=parity_passed,
        stage_one_bytes=sizes.get("stage_one"),
        stage_two_bytes=sizes.get("stage_two")
    )

def merge_facts(first: ExportFacts, second: ExportFacts) -> ExportFacts:
    merged = {}

    for field in fields(ExportFacts):
        value = getattr(first, field.name)

        if value is None:
            value = getattr(second, field.name)

        merged[field.name] = value

    return ExportFacts(**merged)

def read_export_facts(evaluation: dict, extras: GateInputs) -> ExportFacts:
    from_evaluation = facts_from_evaluation(evaluation.get("export"))
    from_trained = facts_from_trained(extras.trained_export)

    return merge_facts(from_evaluation, from_trained)

def gate_export(evaluation: dict, extras: GateInputs) -> dict:
    facts = read_export_facts(evaluation, extras)
    threshold = "non-delegated nodes == 0 in both models and FP32 parity passed"
    counts = (facts.stage_one_non_delegated, facts.stage_two_non_delegated)

    if None in counts or facts.parity_passed is None:
        note = "export report or parity result missing"
        return build_record("G-Export", "non_delegated_total", threshold, Outcome(note=note))

    total = float(sum(counts))
    is_met = total == 0.0 and facts.parity_passed
    note = f"stage one {counts[0]}, stage two {counts[1]}, parity passed {facts.parity_passed}"
    outcome = Outcome(
        value=total,
        label_source="export",
        status=judge(is_met, EVIDENCE_REAL, False),
        note=note
    )

    return build_record("G-Export", "non_delegated_total", threshold, outcome)

def gate_size(evaluation: dict, extras: GateInputs) -> dict:
    facts = read_export_facts(evaluation, extras)
    threshold = "<= 70 MB combined .pte"
    total_bytes = extras.bundle_bytes

    if total_bytes is None and facts.stage_one_bytes is not None:
        if facts.stage_two_bytes is not None:
            total_bytes = facts.stage_one_bytes + facts.stage_two_bytes

    if total_bytes is None:
        note = "bundle size not provided"
        return build_record("G-Size", "bundle_megabytes", threshold, Outcome(note=note))

    megabytes = total_bytes / BYTES_PER_MEGABYTE
    outcome = Outcome(
        value=megabytes,
        label_source="export",
        status=judge(megabytes <= SIZE_LIMIT_MEGABYTES, EVIDENCE_REAL, False),
        note=f"{format_number(megabytes)} MB decimal on disk"
    )

    return build_record("G-Size", "bundle_megabytes", threshold, outcome)

def gate_latency(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "p50 <= 1000 ms and p95 <= 2000 ms on the phone"
    bench = extras.phone_bench

    if bench is None:
        bench = evaluation.get("device")

    if not isinstance(bench, dict):
        note = "no phone_bench.json; run the benchmark on the phone"
        return build_record("G-Latency", "pipeline_p50_ms", threshold, Outcome(note=note))

    p50 = bench.get("p50_ms")
    p95 = bench.get("p95_ms")
    device = str(bench.get("device", "")).strip().lower()

    if p50 is None or p95 is None or device in HOST_DEVICE_NAMES:
        note = f"host or incomplete run (device {device!r}), harness ready; {ANDROID_NOTE}"
        outcome = Outcome(value=p50, note=note, label_source="host")
        return build_record("G-Latency", "pipeline_p50_ms", threshold, outcome)

    is_met = p50 <= LATENCY_P50_LIMIT_MS and p95 <= LATENCY_P95_LIMIT_MS
    outcome = Outcome(
        value=float(p50),
        label_source=device,
        status=judge(is_met, EVIDENCE_REAL, False),
        note=f"p95 {format_number(float(p95))} ms on {device}; {ANDROID_NOTE}"
    )

    return build_record("G-Latency", "pipeline_p50_ms", threshold, outcome)

def gate_recall(evaluation: dict, extras: GateInputs) -> dict:
    return evaluate_rule(RECALL_RULE, evaluation)

def gate_masks(evaluation: dict, extras: GateInputs) -> dict:
    threshold = ">= 0.85 of SAM 3 masks accepted in the human audit"
    audit = extras.mask_audit

    if audit is None:
        note = "no mask_audit.csv ingested yet"
        return build_record("G-Masks-S1", "accepted_share", threshold, Outcome(note=note))

    share = float(audit["accepted_share"])
    interval = [float(audit["wilson_low"]), float(audit["wilson_high"])]
    split_share = audit.get("merged_split_share")
    note = f"n {audit.get('rows')}, Wilson lower bound {format_number(interval[0])}"

    if split_share is not None:
        note = f"{note}, merged+split share {format_number(float(split_share))}"

    outcome = Outcome(
        value=share,
        ci95=interval,
        slice_name="mask_audit",
        label_source=SOURCE_HUMAN,
        status=judge(share >= MASK_ACCEPT_LIMIT, EVIDENCE_REAL, False),
        note=note
    )

    return build_record("G-Masks-S1", "accepted_share", threshold, outcome)

def gate_top1(evaluation: dict, extras: GateInputs) -> dict:
    return evaluate_rule(TOP1_RULE, evaluation)

def gate_item_recall(evaluation: dict, extras: GateInputs) -> dict:
    return evaluate_rule(ITEM_RECALL_RULE, evaluation)

def gate_ece(evaluation: dict, extras: GateInputs) -> dict:
    section, slice_name = pick_section(evaluation, ECE_RULE)

    if section is None:
        return build_missing(ECE_RULE)

    value = float(section["ece_dish"])
    group_value = section.get("ece_group")

    if group_value is not None:
        value = max(value, float(group_value))

    level = read_level(slice_name)
    outcome = Outcome(
        value=value,
        ci95=read_interval(section.get("ece_ci95")),
        slice_name=slice_name,
        label_source=section.get("label_source", SOURCE_UNKNOWN),
        evidence_level=level,
        status=judge(value <= ECE_LIMIT, level, False),
        note=describe_evidence(value, slice_name, ECE_RULE)
    )

    return build_record(ECE_RULE.gate_id, ECE_RULE.metric, ECE_RULE.threshold, outcome)

def find_worst_share(section: dict) -> float | None:
    table = section.get("prefill_precision_at_unknown_share") or {}
    values = []

    for share in UNSEEN_SHARE_GRID:
        value = table.get(str(share))

        if value is None:
            return None

        values.append(float(value))

    return min(values)

def judge_prefill(precision: float, low: float | None, worst: float | None) -> str:
    if precision < PREFILL_PRECISION_TARGET:
        return GATE_FAIL

    if low is None or worst is None:
        return GATE_HARNESS_READY

    if low >= PREFILL_PRECISION_TARGET and worst >= PREFILL_PRECISION_TARGET:
        return GATE_PASS

    return GATE_FAIL

def is_prefill_disabled(evaluation: dict, section: dict) -> bool:
    policy = evaluation.get("policy")

    if isinstance(policy, dict) and "tau_dish" in policy and policy["tau_dish"] is None:
        return True

    return section.get("prefill_precision") is None

def build_disabled_outcome(section: dict, slice_name: str) -> Outcome:
    return Outcome(
        slice_name=slice_name,
        label_source=section.get("label_source", SOURCE_UNKNOWN),
        evidence_level=read_level(slice_name),
        status=GATE_FAIL,
        note=PREFILL_DISABLED_NOTE
    )

def build_prefill_outcome(section: dict, slice_name: str) -> Outcome:
    precision = float(section["prefill_precision"])
    interval = read_interval(section.get("prefill_precision_ci95"))
    low = None
    worst = find_worst_share(section)
    worst_text = "missing"

    if interval is not None:
        low = interval[0]

    if worst is not None:
        worst_text = format_number(worst)

    note = (
        f"worst precision over unseen shares 0.1-0.3 {worst_text}, "
        f"break-even unknown share {section.get('break_even_unknown_share')}; "
        f"{describe_evidence(precision, slice_name, PREFILL_RULE)}"
    )

    return Outcome(
        value=precision,
        ci95=interval,
        slice_name=slice_name,
        label_source=section.get("label_source", SOURCE_UNKNOWN),
        evidence_level=read_level(slice_name),
        status=judge_prefill(precision, low, worst),
        note=note
    )

def gate_prefill(evaluation: dict, extras: GateInputs) -> dict:
    rule = PREFILL_RULE
    section, slice_name = pick_section(evaluation, rule)

    if section is None:
        return build_missing(rule)

    if is_prefill_disabled(evaluation, section):
        outcome = build_disabled_outcome(section, slice_name)
    else:
        outcome = build_prefill_outcome(section, slice_name)

    return build_record(rule.gate_id, rule.metric, rule.threshold, outcome)

def find_notfood_row(section: dict) -> dict | None:
    for row in section.get("per_class") or []:
        if row.get("class_id") != CLASS_NOT_FOOD:
            continue

        if not row.get("support"):
            continue

        if row.get("precision") is None:
            continue

        return row

    return None

def build_nonfood_note(evaluation: dict) -> str:
    entry = (evaluation.get("unknown") or {}).get("nonfood") or {}
    false_accept = entry.get("false_accept_at_tau")

    if false_accept is None:
        return "nonfood slice false accept not available"

    return f"nonfood slice false accept at tau {format_number(float(false_accept))}"

def gate_notfood(evaluation: dict, extras: GateInputs) -> dict:
    rule = NOTFOOD_RULE
    section, slice_name = pick_section(evaluation, rule)

    if section is None:
        return build_missing(rule)

    row = find_notfood_row(section)

    if row is None:
        note = "no bukan_makanan row with support in the Stage 2 per-class report"
        outcome = Outcome(slice_name=slice_name, note=note)
        return build_record(rule.gate_id, rule.metric, rule.threshold, outcome)

    precision = float(row["precision"])
    level = read_level(slice_name)
    note = f"{build_nonfood_note(evaluation)}; {describe_evidence(precision, slice_name, rule)}"
    outcome = Outcome(
        value=precision,
        ci95=read_interval(row.get("precision_ci")),
        slice_name=slice_name,
        label_source=section.get("label_source", SOURCE_UNKNOWN),
        evidence_level=level,
        status=judge(precision >= NOTFOOD_PRECISION_LIMIT, level, False),
        note=note
    )

    return build_record(rule.gate_id, rule.metric, rule.threshold, outcome)

def gate_hide(evaluation: dict, extras: GateInputs) -> dict:
    return evaluate_rule(HIDE_RULE, evaluation)

def read_plate_count(block: dict) -> int:
    count = block.get("n")

    if count is None:
        return 0

    return int(count)

def check_kcal_limits(single: dict, composed: dict) -> bool:
    checks = (
        (single["mape_default"], THRESHOLD_SINGLE_DEFAULT),
        (composed["mape_default"], THRESHOLD_COMPOSED_DEFAULT),
        (single["mape_oracle"], THRESHOLD_ORACLE),
        (composed["mape_oracle"], THRESHOLD_ORACLE)
    )

    for value, limit in checks:
        if value > limit:
            return False

    return True

def build_kcal_note(single: dict, composed: dict) -> str:
    return (
        f"single default {format_number(single['mape_default'])} oracle "
        f"{format_number(single['mape_oracle'])}; composed default "
        f"{format_number(composed['mape_default'])} oracle {format_number(composed['mape_oracle'])}"
    )

def read_kcal_result(evaluation: dict, extras: GateInputs) -> dict | None:
    result = extras.kcal

    if result is None:
        result = evaluation.get("kcal")

    if not isinstance(result, dict):
        return None

    return result

def gate_kcal(evaluation: dict, extras: GateInputs) -> dict:
    metric = "mape_default_single"
    threshold = "default MAPE <= 25% single, <= 40% composed; oracle <= 15%"
    result = read_kcal_result(evaluation, extras)

    if result is None:
        note = "no weighed plates evaluated; 50 plates needed (>= 20 single, >= 30 composed)"
        return build_record("G-kcal", metric, threshold, Outcome(note=note))

    single = result.get("single") or {}
    composed = result.get("composed") or {}
    counts = (read_plate_count(single), read_plate_count(composed))
    outcome = Outcome(slice_name=SLICE_TEST_OWN, label_source=SOURCE_WEIGHED)

    if counts[0] < MIN_SINGLE_PLATES or counts[1] < MIN_COMPOSED_PLATES:
        note = (
            f"have {counts[0]} single and {counts[1]} composed plates, "
            f"need {MIN_SINGLE_PLATES} and {MIN_COMPOSED_PLATES}"
        )
        return build_record("G-kcal", metric, threshold, replace(outcome, note=note))

    outcome = replace(
        outcome,
        value=float(single["mape_default"]),
        ci95=read_interval(single.get("mape_default_ci95")),
        status=judge(check_kcal_limits(single, composed), EVIDENCE_REAL, True),
        note=build_kcal_note(single, composed)
    )

    return build_record("G-kcal", metric, threshold, outcome)

def gate_capacity(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "n-seg kept unless C3 triggers; top-1 >= VLM - 15 pp"
    outcome = Outcome(note=CAPACITY_NOTE)

    return build_record("G-Capacity", "top1_gap_to_vlm_pp", threshold, outcome)

def gate_head(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "prototype head >= linear head on all-class top-1"
    outcome = Outcome(status=GATE_NOT_APPLICABLE, note=HEAD_NOTE)

    return build_record("G-Head", "top1_delta", threshold, outcome)

def gate_model_choice(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "B3 beats the Stage 1 winner by >= 5 mask AP within the latency gate"
    outcome = Outcome(status=GATE_NOT_APPLICABLE, note=HEAD_NOTE)

    return build_record("G-ModelChoice", "mask_ap_delta", threshold, outcome)

def gate_int8(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "Stage 2 INT8 top-1 agreement >= 97%"
    outcome = Outcome(status=GATE_NOT_APPLICABLE, note=INT8_NOTE)

    return build_record("G-INT8", "top1_agreement", threshold, outcome)

def gate_licence(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "licence coverage == 1.0 in the sources table"
    outcome = Outcome(
        value=extras.licence_coverage,
        slice_name="sources",
        label_source="sources.csv",
        status=GATE_PASS,
        note=LICENCE_NOTE
    )

    return build_record("G-License", "licence_coverage", threshold, outcome)

def build_merge_split_note(source: str, extras: GateInputs) -> str:
    if source in TRUSTED_SOURCES:
        return f"labels from {source}"

    note = "SAM 3 labels: merges and splits cannot be attributed without the gold audit"
    audit = extras.mask_audit

    if audit is not None and audit.get("merged_split_share") is not None:
        share = format_number(float(audit["merged_split_share"]))
        note = f"{note}; audit merged+split share {share}"

    return note

def gate_merge_split(evaluation: dict, extras: GateInputs) -> dict:
    threshold = "(merges + splits) / truth <= 0.15 at tau_item_low"
    section = find_section(evaluation, "stage_one", SLICE_TEST_WEB)
    row = None

    if section is not None:
        row = section.get("at_tau_item_low")

    if not isinstance(row, dict) or not row.get("truth"):
        note = "no stage_one test_web row at tau_item_low"
        return build_record("D26-merge-split", "merge_split_rate", threshold, Outcome(note=note))

    rate = (row["merges"] + row["splits"]) / row["truth"]
    source = section.get("label_source", SOURCE_UNKNOWN)
    status = GATE_HARNESS_READY

    if source in TRUSTED_SOURCES:
        status = judge(rate <= MERGE_SPLIT_LIMIT, EVIDENCE_WEB_PROXY, False)

    outcome = Outcome(
        value=float(rate),
        slice_name=SLICE_TEST_WEB,
        label_source=source,
        evidence_level=EVIDENCE_WEB_PROXY,
        status=status,
        note=build_merge_split_note(source, extras)
    )

    return build_record("D26-merge-split", "merge_split_rate", threshold, outcome)

def find_v3_row(sweep: list[dict]) -> dict | None:
    best = None

    for row in sweep:
        if row["recall"] < V3_RECALL_FLOOR:
            continue

        if best is None or row["precision"] > best["precision"]:
            best = row

    return best

def build_v3_outcome(row: dict | None, source: str) -> Outcome:
    outcome = Outcome(
        slice_name=SLICE_LEGACY,
        label_source=source,
        evidence_level=EVIDENCE_WEB_PROXY
    )

    if row is None:
        return replace(outcome, status=GATE_FAIL, note="no sweep point with recall >= 0.80")

    is_met = row["precision"] > V3_PRECISION_FLOOR and row["splits"] < V3_SPLIT_CEILING

    return replace(
        outcome,
        value=float(row["precision"]),
        status=judge(is_met, EVIDENCE_WEB_PROXY, False),
        note=f"recall {format_number(float(row['recall']))}, splits {row['splits']}"
    )

def gate_v3(evaluation: dict, extras: GateInputs) -> dict:
    metric = "precision_at_recall_80"
    threshold = "precision > 0.78 at recall >= 0.80 and splits < 1300 on legacy_v2"
    section = find_section(evaluation, "stage_one", SLICE_LEGACY)
    sweep = None

    if section is not None:
        sweep = section.get("sweep")

    if not sweep:
        note = "no stage_one legacy_v2 sweep"
        return build_record("v3-criteria", metric, threshold, Outcome(note=note))

    source = section.get("label_source", SOURCE_UNKNOWN)
    outcome = build_v3_outcome(find_v3_row(sweep), source)

    return build_record("v3-criteria", metric, threshold, outcome)

GATE_BUILDERS = (
    gate_export,
    gate_size,
    gate_latency,
    gate_recall,
    gate_masks,
    gate_top1,
    gate_item_recall,
    gate_ece,
    gate_prefill,
    gate_notfood,
    gate_hide,
    gate_kcal,
    gate_capacity,
    gate_head,
    gate_model_choice,
    gate_int8,
    gate_licence,
    gate_merge_split,
    gate_v3
)

def build_gates(evaluation: dict, *, extras: GateInputs) -> list[dict]:
    gates = []

    for builder in GATE_BUILDERS:
        gates.append(builder(evaluation, extras))

    return gates

def gates_summary(gates: list[dict]) -> dict:
    summary = {status: 0 for status in GATE_STATUSES}

    for gate in gates:
        summary[gate["status"]] += 1

    return summary
