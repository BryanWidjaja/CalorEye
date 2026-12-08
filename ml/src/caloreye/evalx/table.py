import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

PROGRAM_NAME = "caloreye eval baseline-table"
PREFERRED_SLICES = ("test_own", "test_web", "val", "legacy_v2")
UNKNOWN_SLICES = ("known_non_admitted", "heldout_unseen", "nonfood")
NOT_AVAILABLE = "n/a"
SOURCE_UNKNOWN = "unknown"
GATE_HEADER = "Gate"
METRIC_HEADER = "Metric"
JSON_INDENT = 2

@dataclass
class FootnoteBook:
    lines: list[str] = field(default_factory=list)

    def add(self, text: str) -> int:
        self.lines.append(text)

        return len(self.lines)

@dataclass(frozen=True)
class MetricRow:
    label: str
    part: str
    reader: Callable
    slices: tuple[str, ...] = PREFERRED_SLICES

def escape_cell(text: str) -> str:
    return text.replace("|", "\\|")

def format_number(value: float) -> str:
    return f"{value:.3f}"

def format_value(value: float | None, interval: list | None) -> str:
    if value is None:
        return NOT_AVAILABLE

    text = format_number(float(value))

    if interval is None:
        return text

    return f"{text} [{format_number(float(interval[0]))}, {format_number(float(interval[1]))}]"

def follow(section: dict, path: tuple[str, ...]):
    current = section

    for key in path:
        if not isinstance(current, dict):
            return None

        current = current.get(key)

    return current

def read_path(
        section: dict,
        value_path: tuple[str, ...],
        interval_path: tuple[str, ...] | None
    ) -> tuple[float | None, list | None]:
    value = follow(section, value_path)

    if value is None:
        return None, None

    if interval_path is None:
        return value, None

    return value, follow(section, interval_path)

def read_merge_split(section: dict) -> tuple[float | None, list | None]:
    row = follow(section, ("at_tau_item_low",))

    if not isinstance(row, dict) or not row.get("truth"):
        return None, None

    return (row["merges"] + row["splits"]) / row["truth"], None

def build_metric_rows() -> list[MetricRow]:
    low_row = ("at_tau_item_low",)
    rows = [
        MetricRow(
            "Stage 1 recall at tau_item_low",
            "stage_one",
            partial(read_path, value_path=low_row + ("recall",), interval_path=("recall_ci95",))
        ),
        MetricRow(
            "Stage 1 precision at tau_item_low",
            "stage_one",
            partial(read_path, value_path=low_row + ("precision",), interval_path=None)
        ),
        MetricRow(
            "Stage 1 PQ at tau_item_low",
            "stage_one",
            partial(read_path, value_path=low_row + ("pq",), interval_path=None)
        ),
        MetricRow("Stage 1 merge+split rate", "stage_one", read_merge_split),
        MetricRow(
            "Stage 2 top-1",
            "stage_two",
            partial(read_path, value_path=("top1",), interval_path=("top1_ci95",))
        ),
        MetricRow(
            "Stage 2 macro-F1",
            "stage_two",
            partial(read_path, value_path=("macro_f1",), interval_path=("macro_f1_ci95",))
        ),
        MetricRow(
            "ECE (dish)",
            "stage_two",
            partial(read_path, value_path=("ece_dish",), interval_path=("ece_ci95",))
        ),
        MetricRow(
            "Prefill precision",
            "end_to_end",
            partial(
                read_path,
                value_path=("prefill_precision",),
                interval_path=("prefill_precision_ci95",)
            )
        ),
        MetricRow(
            "Prefill coverage",
            "end_to_end",
            partial(read_path, value_path=("prefill_coverage",), interval_path=None)
        ),
        MetricRow(
            "Hide precision",
            "end_to_end",
            partial(
                read_path,
                value_path=("hide_precision",),
                interval_path=("hide_precision_ci95",)
            )
        )
    ]

    for slice_name in UNKNOWN_SLICES:
        reader = partial(read_path, value_path=("false_accept_at_tau",), interval_path=None)
        label = f"Unknown false accept {slice_name}"
        rows.append(MetricRow(label, "unknown", reader, (slice_name,)))

    return rows

def find_metric(evaluation: dict, row: MetricRow) -> tuple[float | None, list | None, dict, str]:
    part = evaluation.get(row.part)

    if not isinstance(part, dict):
        return None, None, {}, ""

    for slice_name in row.slices:
        section = part.get(slice_name)

        if not isinstance(section, dict):
            continue

        value, interval = row.reader(section)

        if value is not None:
            return value, interval, section, slice_name

    return None, None, {}, ""

def build_metric_cell(name: str, row: MetricRow, evaluation: dict, book: FootnoteBook) -> str:
    value, interval, section, slice_name = find_metric(evaluation, row)

    if value is None:
        return NOT_AVAILABLE

    source = section.get("label_source", SOURCE_UNKNOWN)
    number = book.add(f"{name}, {row.label}: slice {slice_name}, label source {source}")

    return f"{format_value(value, interval)} ({number})"

def index_gates(evaluation: dict) -> dict[str, dict]:
    gates = {}

    for gate in evaluation.get("gates") or []:
        gates[gate["id"]] = gate

    return gates

def list_gate_ids(entries: list[tuple[str, dict]]) -> list[str]:
    gate_ids = []

    for _, evaluation in entries:
        for gate in evaluation.get("gates") or []:
            if gate["id"] not in gate_ids:
                gate_ids.append(gate["id"])

    return gate_ids

def build_gate_cell(name: str, gate: dict | None, book: FootnoteBook) -> str:
    if gate is None:
        return NOT_AVAILABLE

    text = gate["status"]

    if gate.get("value") is not None:
        text = f"{text} {format_value(gate['value'], gate.get('ci95'))}"

    number = book.add(
        f"{name}, {gate['id']}: slice {gate.get('slice')}, "
        f"label source {gate.get('label_source')}, evidence {gate.get('evidence_level')}"
    )

    return f"{text} ({number})"

def build_header(first_header: str, entries: list[tuple[str, dict]]) -> list[str]:
    names = [escape_cell(name) for name, _ in entries]
    cells = " | ".join([first_header, *names])
    separator = " | ".join(["---"] * (len(names) + 1))

    return [f"| {cells} |", f"| {separator} |"]

def build_gate_lines(entries: list[tuple[str, dict]], book: FootnoteBook) -> list[str]:
    lines = build_header(GATE_HEADER, entries)
    indexed = [index_gates(evaluation) for _, evaluation in entries]

    for gate_id in list_gate_ids(entries):
        cells = [gate_id]

        for (name, _), gates in zip(entries, indexed, strict=True):
            cells.append(build_gate_cell(name, gates.get(gate_id), book))

        lines.append(f"| {' | '.join(cells)} |")

    return lines

def build_metric_lines(entries: list[tuple[str, dict]], book: FootnoteBook) -> list[str]:
    lines = build_header(METRIC_HEADER, entries)

    for row in build_metric_rows():
        cells = [row.label]

        for name, evaluation in entries:
            cells.append(build_metric_cell(name, row, evaluation, book))

        lines.append(f"| {' | '.join(cells)} |")

    return lines

def baseline_table(entries: list[tuple[str, dict]]) -> str:
    book = FootnoteBook()
    gate_lines = build_gate_lines(entries, book)
    metric_lines = build_metric_lines(entries, book)
    note_lines = []

    for number, text in enumerate(book.lines, start=1):
        note_lines.append(f"{number}. {escape_cell(text)}")

    sections = [
        "## Gates",
        "",
        *gate_lines,
        "",
        "## Metrics",
        "",
        *metric_lines,
        "",
        "## Footnotes",
        "",
        *note_lines
    ]

    return "\n".join(sections) + "\n"

def parse_eval_argument(text: str) -> tuple[str, Path]:
    name, separator, location = text.partition("=")

    if not separator or not name or not location:
        raise ValueError(f"expected NAME=PATH, found {text!r}")

    return name, Path(location)

def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(prog=PROGRAM_NAME)
    parser.add_argument("--eval", action="append", required=True, dest="evals", metavar="NAME=PATH")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args(argv)
    entries = []

    for text in arguments.evals:
        name, location = parse_eval_argument(text)
        evaluation = json.loads(location.read_text(encoding="utf-8"))
        entries.append((name, evaluation))

    table = baseline_table(entries)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(table, encoding="utf-8")
    return [f"wrote {arguments.output}"]

if __name__ == "__main__":
    for report_line in main():
        sys.stdout.write(report_line + "\n")
