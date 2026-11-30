"""Prepare the official convolution wheel as small Docker layers in twelve groups."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from extract_bundle import EXPECTED_MANIFEST_SHA
from prepare_bundle import PINNED, fetch

CHUNK_BYTES = 320 * 1024
PARTS_PER_GROUP = 50


def prepare(root):
    images = root / "images"
    if images.exists():
        raise RuntimeError("Image contexts already exist; choose a new output directory")
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    name, expected, url = PINNED[0]
    wheel = fetch(name, expected, url, downloads)
    common = root / "common"
    common.mkdir()
    with zipfile.ZipFile(wheel) as archive:
        licenses = [member for member in archive.namelist() if not member.endswith("/")
                    and ".dist-info/" in member
                    and ("/licenses/" in member or Path(member).name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "AUTHORS")))]
        if not licenses:
            raise RuntimeError("Missing original convolution wheel license")
        for member in licenses:
            target = common / "licenses" / member
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    parts = []
    groups = []
    with wheel.open("rb") as stream:
        while data := stream.read(CHUNK_BYTES):
            number = len(parts)
            group = number // PARTS_PER_GROUP
            tag = f"conv-small-{group:02d}"
            relative = f"conv-parts/conv.part.{number:03d}"
            target = images / tag / "bundle" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            part = {"path": relative, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            parts.append(part)
            if len(groups) <= group:
                groups.append({"tag": tag, "parts": [], "data_bytes": 0})
            groups[group]["parts"].append(relative)
            groups[group]["data_bytes"] += len(data)
    if len(parts) != 600 or len(groups) != 12:
        raise RuntimeError("Unexpected original wheel segmentation")
    manifest = {"schema": 1, "files": [{"name": name, "size": wheel.stat().st_size,
                "sha256": expected, "source": url, "parts": parts}]}
    raw_manifest = (json.dumps(manifest, indent=2) + "\n").encode()
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    (common / "conv-manifest.json").write_bytes(raw_manifest)
    source = Path(__file__).with_name("extract_bundle.py").read_text()
    assert source.count(EXPECTED_MANIFEST_SHA) == 1
    assert source.count('bundle / "manifest.json"') == 1
    source = source.replace(EXPECTED_MANIFEST_SHA, manifest_sha, 1)
    source = source.replace('bundle / "manifest.json"', 'bundle / "conv-manifest.json"', 1)
    (common / "restore_conv.py").write_text(source)
    restorer_sha = hashlib.sha256(source.encode()).hexdigest()
    (common / "NOTICE.txt").write_text(
        "Unmodified official causal-conv1d 1.7.0 wheel for cp312, torch2.10, cu12, ABI TRUE.\n"
        "Small file layers are transfer segments; all twelve groups restore ONE wheel.\n"
        "Original source/hash: conv-manifest.json; original notices: licenses/.\n"
        "No OS, Python, model or credentials. Extract without starting containers.\n")
    for group in groups:
        context = images / group["tag"]
        shutil.copytree(common, context / "common")
        dockerfile = ["FROM scratch",
                      'LABEL org.opencontainers.image.source="https://github.com/zzf2026-svg/temp5"',
                      'LABEL org.opencontainers.image.description="One convolution wheel transport group; each data layer <=320 KiB; file transport only"',
                      'LABEL org.opencontainers.image.licenses="BSD-3-Clause"',
                      "COPY common/ /bundle/"]
        for relative in group["parts"]:
            dockerfile.append(f"COPY bundle/{relative} /bundle/{relative}")
        dockerfile.append('CMD ["/file-transfer-only"]')
        (context / "Dockerfile").write_text("\n".join(dockerfile) + "\n")
    index = {"chunk_bytes": CHUNK_BYTES, "parts_per_group": PARTS_PER_GROUP,
             "manifest_sha256": manifest_sha, "restorer_sha256": restorer_sha, "groups": groups}
    (root / "transport-index.json").write_text(json.dumps(index, indent=2) + "\n")
    verify = root / "verify-bundle"
    shutil.copytree(common, verify)
    for group in groups:
        for relative in group["parts"]:
            target = verify / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(images / group["tag"] / "bundle" / relative, target)
    subprocess.run([sys.executable, "-I", "-S", "-B", str(verify / "restore_conv.py"),
                    str(verify), str(root / "verified-wheelhouse")], check=True)
    print("CONV_SMALL_LAYERS=OK GROUPS=12 DATA_PARTS=600 CHUNK_BYTES=" + str(CHUNK_BYTES), flush=True)
    print("CONV_MANIFEST_SHA256=" + manifest_sha, flush=True)
    print("CONV_RESTORER_SHA256=" + restorer_sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output.resolve())
