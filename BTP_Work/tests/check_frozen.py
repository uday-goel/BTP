"""Verify frozen src/ and results/ files unchanged relative to BTP.zip.

A7 rule:
- results/summary.md and STATUS.md are treated as append-only: the old content
  from BTP.zip must be an exact byte-for-byte prefix of the current file.
- All other frozen src/ and results/ files in BTP.zip must be byte-identical.
"""
import sys
import zipfile
from pathlib import Path

BTP_ZIP = Path(r"D:\Downloads\BTP.zip")
WORK_DIR = Path(r"D:\Downloads\BTP\BTP_Work")

APPEND_ONLY_FILES = {"results/summary.md", "STATUS.md"}

mismatches = []
checked = 0

with zipfile.ZipFile(BTP_ZIP) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        fname = info.filename.replace("\\", "/")
        prefix = "BTP/BTP_Work/"
        if not fname.startswith(prefix):
            continue
        rel = fname[len(prefix):]

        is_append_only = rel in APPEND_ONLY_FILES
        is_frozen = (rel.startswith("src/") or rel.startswith("results/")) and not rel.startswith("results/v2/")
        if not (is_append_only or is_frozen):
            continue

        disk = WORK_DIR / rel
        if not disk.exists():
            mismatches.append(f"MISSING: {rel}")
            continue

        zip_bytes = zf.read(info.filename)
        disk_bytes = disk.read_bytes()

        if is_append_only:
            if not disk_bytes.startswith(zip_bytes):
                mismatches.append(f"APPEND_ONLY_VIOLATION (old content is not exact prefix): {rel}")
        else:
            if zip_bytes != disk_bytes:
                mismatches.append(f"CHANGED: {rel}")
        checked += 1

print(f"Checked {checked} frozen/append-only files from BTP.zip.")
if mismatches:
    for m in mismatches:
        print(m)
    sys.exit(1)
else:
    print("All frozen src/ and results/ files byte-identical, and STATUS.md / results/summary.md are exact append-only. OK.")
