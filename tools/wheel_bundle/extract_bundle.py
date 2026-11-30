"""Verify and reconstruct transported wheels without installing anything."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

EXPECTED_MANIFEST_SHA = "884e132444bf6d5a3754bbeff649a487b11eeb3d989d0b27df1e9f49838733ee"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def extract(bundle, wheelhouse):
    manifest_file = bundle / "manifest.json"
    if digest(manifest_file) != EXPECTED_MANIFEST_SHA:
        raise RuntimeError("BUNDLE_MANIFEST_HASH_MISMATCH")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    wheelhouse.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in manifest["files"]:
        name = item["name"]
        if Path(name).name != name or not name.endswith(".whl"):
            raise RuntimeError("INVALID_WHEEL_NAME")
        target = wheelhouse / name
        if target.exists():
            if not target.is_file() or digest(target) != item["sha256"]:
                raise RuntimeError("EXISTING_WHEEL_HASH_MISMATCH=" + name)
            print("WHEEL_REUSE=" + name, flush=True)
            count += 1
            continue
        descriptor, temporary = tempfile.mkstemp(prefix=".reconstruct-", dir=wheelhouse)
        part = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as output:
                segments = item.get("parts") or [{"path": item["path"], "size": item["size"], "sha256": item["sha256"]}]
                for segment in segments:
                    relative = Path(segment["path"])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise RuntimeError("INVALID_BUNDLE_PATH")
                    source = bundle / relative
                    if source.is_symlink() or not source.is_file() or source.stat().st_size != segment["size"]:
                        raise RuntimeError("MISSING_OR_INVALID_SEGMENT=" + relative.name)
                    value = hashlib.sha256()
                    with source.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            value.update(chunk)
                            output.write(chunk)
                    if value.hexdigest() != segment["sha256"]:
                        raise RuntimeError("SEGMENT_HASH_MISMATCH=" + relative.name)
            if part.stat().st_size != item["size"] or digest(part) != item["sha256"]:
                raise RuntimeError("WHEEL_HASH_MISMATCH=" + name)
            os.replace(part, target)
        finally:
            part.unlink(missing_ok=True)
        print("WHEEL_HASH=OK " + name, flush=True)
        count += 1
    print(f"WHEELS_READY=OK FILES={count} INSTALL=NOT_RUN", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("wheelhouse", type=Path)
    args = parser.parse_args()
    try:
        extract(args.bundle.resolve(strict=True), args.wheelhouse.resolve())
    except Exception as exc:
        print(f"WHEEL_EXTRACT=FAIL {type(exc).__name__}: {exc}", flush=True)
        raise SystemExit(1)
