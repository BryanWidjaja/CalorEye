import hashlib
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

STAGE_ONE_NAME = "stage_one.pte"
STAGE_TWO_NAME = "stage_two.pte"
LABEL_SPACE_NAME = "label_space.json"
POLICY_NAME = "policy.json"
BUNDLE_MANIFEST_NAME = "bundle_manifest.json"
TRAINED_EXPORT_NAME = "trained_export.json"
EVAL_NAME = "eval.json"
SHA256SUMS_NAME = "SHA256SUMS.txt"
MODELS_DIR_NAME = "models"
ARCHIVE_DIR_NAME = "archive"
PROTECTED_DIR_NAMES = ("baseline-v1", "baseline-v2")
RESERVED_BUNDLE_IDS = (ARCHIVE_DIR_NAME,) + PROTECTED_DIR_NAMES
BUNDLE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
ARCHIVE_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
TEMPORARY_SUFFIX = ".partial"
HASH_CHUNK_BYTES = 1024 * 1024
EMPTY_BYTES = b""
SUMS_SEPARATOR = "  "
LINE_ENDING = "\n"

def sha256_file(file_path: Path) -> str:
    if not file_path.is_file():
        raise FileNotFoundError(f"expected a file at {file_path}, found none")

    digest = hashlib.sha256()

    with file_path.open("rb") as source:
        for chunk in iter(lambda: source.read(HASH_CHUNK_BYTES), EMPTY_BYTES):
            digest.update(chunk)

    return digest.hexdigest()

def bundle_dir(data_root: Path, bundle_id: str) -> Path:
    is_valid = BUNDLE_ID_PATTERN.fullmatch(bundle_id) is not None

    if not is_valid or bundle_id in RESERVED_BUNDLE_IDS:
        raise ValueError(
            f"expected a bundle id of letters, digits, dot, dash and underscore "
            f"that is not one of {RESERVED_BUNDLE_IDS}, found {bundle_id!r}"
        )

    return data_root / MODELS_DIR_NAME / bundle_id

def check_target_allowed(target_path: Path) -> None:
    for part in target_path.resolve().parts:
        if part in PROTECTED_DIR_NAMES:
            raise ValueError(f"expected a target outside {PROTECTED_DIR_NAMES}, found {target_path}")

def read_archive_stamp(target_path: Path) -> str:
    modified_at = datetime.fromtimestamp(target_path.stat().st_mtime, UTC)

    return modified_at.strftime(ARCHIVE_STAMP_FORMAT)

def archive_existing(target_path: Path) -> Path:
    stamp = read_archive_stamp(target_path)
    archive_path = target_path.parent / ARCHIVE_DIR_NAME / stamp / target_path.name

    if archive_path.exists():
        raise FileExistsError(f"expected a free archive slot, found {archive_path}")

    archive_path.parent.mkdir(parents=True)
    shutil.copy2(target_path, archive_path)

    return archive_path

def publish_file(source_path: Path, target_path: Path) -> Path:
    check_target_allowed(target_path)
    source_hash = sha256_file(source_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and sha256_file(target_path) == source_hash:
        return target_path

    if target_path.exists():
        archive_existing(target_path)

    partial_path = target_path.with_name(target_path.name + TEMPORARY_SUFFIX)
    shutil.copyfile(source_path, partial_path)
    partial_path.replace(target_path)

    return target_path

def copy_into_bundle(source_path: Path, bundle: Path, name: str) -> Path:
    target_path = bundle / name
    check_target_allowed(target_path)
    source_hash = sha256_file(source_path)

    if target_path.exists() and sha256_file(target_path) != source_hash:
        raise FileExistsError(f"expected no different file at {target_path}, found one")

    if target_path.exists():
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, target_path)

    return target_path

def write_sha256sums(directory: Path) -> Path:
    sums_path = directory / SHA256SUMS_NAME
    lines = []

    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file() or file_path.name == SHA256SUMS_NAME:
            continue

        lines.append(f"{sha256_file(file_path)}{SUMS_SEPARATOR}{file_path.name}{LINE_ENDING}")

    sums_path.write_text("".join(lines), encoding="utf-8", newline=LINE_ENDING)

    return sums_path
