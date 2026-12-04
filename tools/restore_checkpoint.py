"""Restore the supplied 20-run archive into a new directory, excluding locks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True,
                        help="Parent directory in which a new wgns_out/ will be created")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "artifacts/source_manifest.json").read_text())
    entry = next(x for x in manifest["additional_source_archives"]
                 if x["path"] == "artifacts/wgns_d1_20runs.zip")
    archive = root / entry["path"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != entry["sha256"]:
        raise SystemExit("Archive checksum mismatch; nothing restored.")
    parent = Path(args.destination).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / "wgns_out"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {target}")
    count = 0
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=parent) as tmp:
        staging = Path(tmp)
        for item in z.infolist():
            rel = PurePosixPath(item.filename)
            if (rel.is_absolute() or ".." in rel.parts or not rel.parts
                    or rel.parts[0] != "wgns_out"
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise SystemExit(f"Unsafe archive member: {item.filename}")
            if item.is_dir() or rel.suffix == ".lock":
                continue
            output = staging.joinpath(*rel.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, output.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
        (staging / "wgns_out").rename(target)
    print(f"Restored {count} files to {target}; transient lock files omitted.")


if __name__ == "__main__":
    main()
