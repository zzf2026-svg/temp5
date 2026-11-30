"""Prepare small file images from the already verified official wheel bundle."""

import argparse
import json
from pathlib import Path
import shutil

from extract_bundle import extract


def prepare(bundle, output):
    if output.exists():
        raise RuntimeError("Output already exists; use a new output directory")
    # Reconstruct and verify all six original wheel hashes before publishing.
    extract(bundle, output / "verified-wheels")
    manifest = json.loads((bundle / "manifest.json").read_text())
    conv = manifest["files"][0]
    core = next(item for item in manifest["files"] if item["name"].startswith("fla_core-"))
    auxiliary = [item for item in manifest["files"] if item["name"].startswith(("einops-", "ninja-", "packaging-"))]
    entries = [("fla-core-0.6.0", [core["path"]]),
               ("deps-20261130", [item["path"] for item in auxiliary])]
    entries += [(f"conv-part-{index:02d}", [part["path"]]) for index, part in enumerate(conv["parts"])]
    index = []
    for tag, paths in entries:
        context = output / "images" / tag
        target = context / "bundle"
        target.mkdir(parents=True)
        # All images carry the same pinned manifest, original notices and restorer.
        for name in ("manifest.json", "NOTICE.txt"):
            shutil.copy2(bundle / name, target / name)
        shutil.copytree(bundle / "licenses", target / "licenses")
        shutil.copy2(Path(__file__).with_name("extract_bundle.py"), target / "restore_wheels.py")
        for relative in paths:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundle / relative, destination)
        (context / "Dockerfile").write_text(
            "FROM scratch\n"
            'LABEL org.opencontainers.image.source="https://github.com/zzf2026-svg/temp5"\n'
            'LABEL org.opencontainers.image.description="Small verified wheel files or one convolution wheel segment; file transport only"\n'
            'LABEL org.opencontainers.image.licenses="BSD-3-Clause AND MIT AND Apache-2.0 AND BSD-2-Clause"\n'
            "COPY bundle/ /bundle/\n"
            'CMD ["/file-transfer-only"]\n', encoding="utf-8")
        index.append({"tag": tag, "paths": paths, "data_bytes": sum((bundle / p).stat().st_size for p in paths)})
    (output / "transport-index.json").write_text(json.dumps(index, indent=2) + "\n")
    print("SPLIT_CONTEXTS=OK IMAGES=" + str(len(entries)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.bundle.resolve(strict=True), args.output.resolve())
