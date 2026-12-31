#!/usr/bin/env python3
"""
organize_photos.py
==================

Recursively scan a directory of photos/videos whose filenames contain embedded
dates, then organize them into per-date folders named YYYY-MM-DD.

Default mode is a DRY-RUN: a manifest (CSV + JSON) and a preview table are
produced, but no file is touched. Pass --apply to actually move the files, or
--apply --copy to copy them instead.

Date extraction priority (first hit wins):
  1. Filename patterns: YYYY-MM-DD (optional time), YYYYMMDD (optional HHMMSS),
     DD-MM-YYYY / MM-DD-YYYY (ambiguous day/month resolved to a valid calendar
     date, day-first preferred).
  2. 13-digit Unix millisecond timestamps (e.g. PhotoEditor_1591234567890.jpg).
  3. EXIF DateTimeOriginal (images only; Pillow or ExifRead, optional).
  4. File modification time (unless --no-mtime-fallback is given).

Files for which no date can be determined land in an "unsorted" folder.

Usage:
    python organize_photos.py --source <path> --destination <path>
    python organize_photos.py --source <path> --destination <path> --apply
    python organize_photos.py --source <path> --destination <path> --apply --copy --structure nested

Requires Python 3.10+. Pillow/ExifRead are optional and only used for EXIF
extraction; everything else works with the standard library alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".bmp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm", ".m4v"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

UNSORTED_FOLDER = "unsorted"
MANIFEST_CSV_NAME = "manifest.csv"
MANIFEST_JSON_NAME = "manifest.json"
ACTION_LOG_NAME = "action_log.csv"

EXIF_TAG_DATETIME_ORIGINAL = 36867  # 0x9003 DateTimeOriginal
EXIF_TAG_DATETIME = 306             # 0x0132 DateTime
EXIF_IFD_POINTER = 0x8765           # pointer to the EXIF IFD

# --- Filename patterns -------------------------------------------------------
# YYYY-MM-DD with an optional time part. The time part tolerates the separators
# used in the wild: "2020-05-06_123456"? (no, time needs separators), WhatsApp's
# "2021-03-14 at 10.22.01" (date matched, time ignored) and Screenshot's
# "2020-07-01-09-15-33". Lookarounds keep matches inside longer digit runs out.
_ISO_RE = re.compile(
    r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})"
    r"(?:[T_\s\-]+(\d{1,2})[:.\-](\d{1,2})[:.\-](\d{1,2}))?"
    r"(?!\d)"
)
# YYYYMMDD with an optional HHMMSS, with or without a separator:
# "VID_20200506_190234" -> 2020-05-06 19:02:34.
_COMPACT_RE = re.compile(
    r"(?<!\d)(\d{4})(\d{2})(\d{2})(?:[_-]?(\d{2})(\d{2})(\d{2}))?(?!\d)"
)
# DD-MM-YYYY or MM-DD-YYYY (same separator twice, e.g. "22-05-2020" or
# "05/06/2020"). Disambiguation happens in code, not in the regex.
_DAY_MONTH_RE = re.compile(r"(?<!\d)(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?!\d)")
# 13-digit Unix millisecond timestamp, e.g. "PhotoEditor_1591234567890".
_UNIX_MS_RE = re.compile(r"(?<!\d)(\d{13})(?!\d)")


@dataclass
class MediaRecord:
    """One scanned file and everything learned about it."""

    source_path: Path
    filename: str
    extension: str
    size_bytes: int
    parsed_date: Optional[datetime] = None
    extraction_method: str = "none"
    target_path: Optional[Path] = None
    conflict_renamed: bool = False
    status: str = "pending"  # pending | moved | copied | failed
    error: str = ""


def _valid_datetime(year: int, month: int, day: int,
                    hour: int = 0, minute: int = 0, second: int = 0) -> Optional[datetime]:
    """Build a datetime, returning None for impossible calendar dates."""
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def extract_filename_datetime(stem: str) -> tuple[Optional[datetime], str]:
    """Extract a date/time from a filename stem using the priority patterns.

    Returns (datetime, method_name) or (None, "none").
    """
    # 1a) ISO-style YYYY-MM-DD, optionally followed by a time.
    for match in _ISO_RE.finditer(stem):
        year, month, day = (int(match.group(i)) for i in (1, 2, 3))
        hour = int(match.group(4)) if match.group(4) else 0
        minute = int(match.group(5)) if match.group(5) else 0
        second = int(match.group(6)) if match.group(6) else 0
        dt = _valid_datetime(year, month, day, hour, minute, second)
        if dt is not None:
            return dt, "filename:YYYY-MM-DD"

    # 1b) Compact YYYYMMDD, optionally followed by HHMMSS.
    for match in _COMPACT_RE.finditer(stem):
        year, month, day = (int(match.group(i)) for i in (1, 2, 3))
        hour = int(match.group(4)) if match.group(4) else 0
        minute = int(match.group(5)) if match.group(5) else 0
        second = int(match.group(6)) if match.group(6) else 0
        dt = _valid_datetime(year, month, day, hour, minute, second)
        if dt is not None:
            return dt, "filename:YYYYMMDD"

    # 1c) DD-MM-YYYY / MM-DD-YYYY. Day-first is tried first (it is the documented
    # preference); when day > 12 only day-first can be valid, when month > 12
    # only month-first can be valid, and when both are valid day-first wins.
    for match in _DAY_MONTH_RE.finditer(stem):
        first, second, year = int(match.group(1)), int(match.group(3)), int(match.group(4))
        dt = _valid_datetime(year, second, first)  # DD-MM-YYYY
        if dt is not None:
            return dt, "filename:DD-MM-YYYY"
        dt = _valid_datetime(year, first, second)  # MM-DD-YYYY
        if dt is not None:
            return dt, "filename:MM-DD-YYYY"

    # 2) 13-digit Unix millisecond timestamp, interpreted as UTC.
    match = _UNIX_MS_RE.search(stem)
    if match:
        try:
            dt = datetime.fromtimestamp(int(match.group(1)) / 1000, tz=timezone.utc)
            return dt.replace(tzinfo=None), "filename:unix-ms"
        except (OverflowError, OSError, ValueError):
            pass

    return None, "none"


def _parse_exif_value(value: str) -> Optional[datetime]:
    """Parse common EXIF date string representations."""
    value = value.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def extract_exif_datetime(path: Path) -> Optional[datetime]:
    """Read EXIF DateTimeOriginal with Pillow, falling back to ExifRead.

    Both libraries are optional; any import or parsing failure simply yields
    None so the caller can fall back to the file modification time.
    """
    try:
        from PIL import Image  # type: ignore
    except ImportError:
        Image = None

    if Image is not None:
        try:
            with Image.open(path) as img:
                exif = img.getexif()
                ifd = exif.get_ifd(EXIF_IFD_POINTER)
                value = (
                    ifd.get(EXIF_TAG_DATETIME_ORIGINAL)
                    or exif.get(EXIF_TAG_DATETIME_ORIGINAL)
                    or exif.get(EXIF_TAG_DATETIME)
                )
                if value:
                    return _parse_exif_value(str(value))
        except Exception:
            pass  # unreadable/corrupt file: fall through to ExifRead/mtime

    try:
        import exifread  # type: ignore
    except ImportError:
        return None

    try:
        with open(path, "rb") as handle:
            tags = exifread.process_file(handle, details=False)
        value = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        if value is not None:
            return _parse_exif_value(str(value))
    except Exception:
        pass
    return None


def resolve_record_date(record: MediaRecord, use_mtime_fallback: bool) -> None:
    """Fill in parsed_date and extraction_method for one record."""
    stem = os.path.splitext(record.filename)[0]
    dt, method = extract_filename_datetime(stem)

    if dt is None and record.extension in IMAGE_EXTENSIONS:
        dt = extract_exif_datetime(record.source_path)
        if dt is not None:
            method = "exif:DateTimeOriginal"

    if dt is None and use_mtime_fallback:
        try:
            dt = datetime.fromtimestamp(record.source_path.stat().st_mtime)
            method = "mtime"
        except OSError:
            dt = None

    record.parsed_date = dt
    record.extraction_method = method if dt is not None else "none"


def date_folder_name(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


def target_folder_for(destination: Path, dt: Optional[datetime], nested: bool) -> Path:
    """Destination folder for a record; date folders are only created on use."""
    if dt is None:
        return destination / UNSORTED_FOLDER
    if nested:
        return destination / f"{dt.year:04d}" / date_folder_name(dt)
    return destination / date_folder_name(dt)


def _norm(path: Path) -> str:
    """Normalize a path for collision comparisons (case-insensitive on Windows)."""
    return os.path.normcase(str(path))


def assign_unique_destination(desired: Path, reserved: set[str]) -> tuple[Path, bool]:
    """Return a free destination path, appending _1, _2, ... on collisions.

    Both existing files and targets already assigned during this run are
    considered, so two identical names from different source folders never
    overwrite each other.
    """
    if not desired.exists() and _norm(desired) not in reserved:
        return desired, False
    counter = 1
    while True:
        candidate = desired.with_name(f"{desired.stem}_{counter}{desired.suffix}")
        if not candidate.exists() and _norm(candidate) not in reserved:
            return candidate, True
        counter += 1


def destination_inside_source(source: Path, destination: Path) -> bool:
    """True when the destination tree lies inside the source tree (and differs
    from it), in which case it must be excluded from scanning."""
    src = source.resolve()
    dst = destination.resolve()
    return dst != src and src in dst.parents


def scan_source(source: Path, destination: Path, exclude_destination: bool) -> list[Path]:
    """Recursively collect media files, pruning the destination tree if needed."""
    found: list[Path] = []
    dst = destination.resolve()
    for root, dirs, files in os.walk(source):
        root_path = Path(root)
        if exclude_destination:
            kept = []
            for directory in dirs:
                resolved = (root_path / directory).resolve()
                # Prune the destination folder itself and everything under it.
                if resolved == dst or dst in resolved.parents:
                    continue
                kept.append(directory)
            dirs[:] = kept
        for name in files:
            path = root_path / name
            if path.suffix.lower() not in MEDIA_EXTENSIONS:
                continue
            if exclude_destination:
                resolved = path.resolve()
                if resolved == dst or dst in resolved.parents:
                    continue
            found.append(path)
    found.sort(key=lambda p: str(p).lower())
    return found


def build_records(paths: list[Path], destination: Path, nested: bool,
                  use_mtime_fallback: bool) -> list[MediaRecord]:
    """Create a record per file: metadata, parsed date, and planned target."""
    records: list[MediaRecord] = []
    reserved: set[str] = set()
    for path in paths:
        record = MediaRecord(
            source_path=path,
            filename=path.name,
            extension=path.suffix.lower(),
            size_bytes=path.stat().st_size,
        )
        resolve_record_date(record, use_mtime_fallback)
        folder = target_folder_for(destination, record.parsed_date, nested)
        desired = folder / record.filename
        final, renamed = assign_unique_destination(desired, reserved)
        record.target_path = final
        record.conflict_renamed = renamed
        reserved.add(_norm(final))
        records.append(record)
    return records


def write_manifest(records: list[MediaRecord], report_dir: Path) -> tuple[Path, Path]:
    """Write the pre-move manifest as CSV and JSON (always before any move)."""
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "full_path": str(record.source_path),
            "filename": record.filename,
            "extension": record.extension,
            "size_bytes": record.size_bytes,
            "parsed_date": record.parsed_date.date().isoformat() if record.parsed_date else "",
            "extraction_method": record.extraction_method,
            "target_path": str(record.target_path) if record.target_path else "",
            "status": record.status,
        }
        for record in records
    ]
    csv_path = report_dir / MANIFEST_CSV_NAME
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else
                                ["full_path", "filename", "extension", "size_bytes",
                                 "parsed_date", "extraction_method", "target_path", "status"])
        writer.writeheader()
        writer.writerows(rows)
    json_path = report_dir / MANIFEST_JSON_NAME
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    return csv_path, json_path


def write_action_log(records: list[MediaRecord], report_dir: Path) -> Path:
    """Write the post-execution action log (one row per file)."""
    report_dir.mkdir(parents=True, exist_ok=True)
    log_path = report_dir / ACTION_LOG_NAME
    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source_path", "destination_path", "date_used",
                         "extraction_method", "status", "error"])
        for record in records:
            writer.writerow([
                str(record.source_path),
                str(record.target_path) if record.target_path else "",
                record.parsed_date.date().isoformat() if record.parsed_date else "",
                record.extraction_method,
                record.status,
                record.error,
            ])
    return log_path


def cleanup_empty_dirs(folder: Path, stop_at: Path) -> None:
    """Best-effort removal of empty directories left behind by a failed move.

    Only empty directories are removed (os.rmdir refuses non-empty ones), and
    nothing is ever removed past the destination root.
    """
    current = folder
    while current != stop_at and stop_at in current.parents:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def apply_plan(records: list[MediaRecord], destination: Path, copy: bool) -> None:
    """Execute the planned moves/copies. Failures are logged and skipped."""
    for record in records:
        if record.target_path is None:
            continue
        try:
            record.target_path.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                shutil.copy2(record.source_path, record.target_path)
                record.status = "copied"
            else:
                shutil.move(str(record.source_path), str(record.target_path))
                record.status = "moved"
        except OSError as exc:
            record.status = "failed"
            record.error = str(exc)
            cleanup_empty_dirs(record.target_path.parent, destination)


def print_preview(records: list[MediaRecord], destination: Path, copy: bool) -> None:
    """Dry-run preview table: file, parsed date, target folder, method."""
    headers = ("FILE", "DATE", "METHOD", "TARGET FOLDER", "ACTION")
    rows = []
    for record in records:
        folder = record.target_path.parent if record.target_path else Path("?")
        try:
            folder_text = str(folder.relative_to(destination))
        except ValueError:
            folder_text = str(folder)
        rows.append((
            record.filename,
            record.parsed_date.date().isoformat() if record.parsed_date else "(unsorted)",
            record.extraction_method,
            folder_text,
            "copy" if copy else "move",
        ))
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    print(line.format(*headers))
    print(line.format(*("-" * w for w in widths)))
    for row in rows:
        print(line.format(*row))


def print_summary(records: list[MediaRecord], apply_mode: bool, copy: bool) -> None:
    """Print totals, skip/conflict counts, and the covered date range."""
    dated = [r.parsed_date for r in records if r.parsed_date is not None]
    moved = sum(1 for r in records if r.status in ("moved", "copied"))
    failed = sum(1 for r in records if r.status == "failed")
    conflicts = sum(1 for r in records if r.conflict_renamed)
    action = "copied" if copy else "moved"
    if not apply_mode:
        action = "would " + action
    print("\n=== Summary ===")
    print(f"Total files scanned : {len(records)}")
    print(f"Files {action} : {moved if apply_mode else sum(1 for r in records)}")
    print(f"Files skipped/failed: {failed if apply_mode else 0}")
    print(f"Conflicts renamed   : {conflicts}")
    if dated:
        print(f"Date range covered  : {min(dated).date().isoformat()} -> {max(dated).date().isoformat()}")
    else:
        print("Date range covered  : (no dated files)")
    unsorted_count = sum(1 for r in records if r.parsed_date is None)
    if unsorted_count:
        print(f"Unsorted files      : {unsorted_count} (see manifest)")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Organize photos/videos into YYYY-MM-DD folders based on dates "
                    "embedded in filenames (EXIF and mtime as fallbacks). "
                    "Defaults to a dry-run; pass --apply to execute.",
    )
    parser.add_argument("--source", required=True, help="Directory to scan recursively.")
    parser.add_argument("--destination", required=True, help="Root folder for organized output.")
    parser.add_argument("--apply", action="store_true",
                        help="Actually move/copy files. Without this flag only a preview is produced.")
    parser.add_argument("--copy", action="store_true",
                        help="Copy instead of move (originals are kept).")
    parser.add_argument("--structure", choices=["flat", "nested"], default="flat",
                        help="flat: YYYY-MM-DD folders; nested: YYYY/YYYY-MM-DD folders.")
    parser.add_argument("--report-dir", default=None,
                        help="Where to write manifest.csv, manifest.json and action_log.csv "
                             "(default: the destination folder).")
    parser.add_argument("--no-mtime-fallback", action="store_true",
                        help="Do not fall back to file modification time; files without a "
                             "filename/EXIF date go to the 'unsorted' folder instead.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    source = Path(args.source).expanduser()
    destination = Path(args.destination).expanduser()

    if not source.is_dir():
        print(f"error: source directory not found: {source}", file=sys.stderr)
        return 2
    if destination.exists() and not destination.is_dir():
        print(f"error: destination exists and is not a directory: {destination}", file=sys.stderr)
        return 2

    exclude_destination = destination_inside_source(source, destination)
    paths = scan_source(source, destination, exclude_destination)
    records = build_records(paths, destination, args.structure == "nested",
                            use_mtime_fallback=not args.no_mtime_fallback)

    report_dir = Path(args.report_dir).expanduser() if args.report_dir else destination

    # The manifest is always written first, before any file is moved.
    manifest_csv, manifest_json = write_manifest(records, report_dir)

    if not args.apply:
        print(f"DRY-RUN: {len(records)} file(s) found. No files were modified.")
        print(f"Manifest: {manifest_csv} , {manifest_json}")
        print()
        print_preview(records, destination, args.copy)
        for record in records:
            record.status = "planned"
        log_path = write_action_log(records, report_dir)
        print(f"\nAction log (planned): {log_path}")
        print("Re-run with --apply to execute.")
        print_summary(records, apply_mode=False, copy=args.copy)
        return 0

    apply_plan(records, destination, args.copy)
    log_path = write_action_log(records, report_dir)
    print(f"Applied {'copy' if args.copy else 'move'} for {len(records)} file(s).")
    print(f"Action log: {log_path}")
    print_summary(records, apply_mode=True, copy=args.copy)
    failed = sum(1 for r in records if r.status == "failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
