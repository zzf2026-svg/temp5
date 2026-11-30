"""Split the original FLA core wheel into independently transported small images."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from extract_bundle import EXPECTED_MANIFEST_SHA
from prepare_bundle import PINNED, fetch

CHUNK_BYTES = 320 * 1024


def prepare(root):
    images = root / "images"
    if images.exists():
        raise RuntimeError("Image contexts already exist; use a new output directory")
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    name, expected, url = next(item for item in PINNED if item[0].startswith("fla_core-"))
    wheel = fetch(name, expected, url, downloads)
    common = root / "common"
    common.mkdir()
    with zipfile.ZipFile(wheel) as archive:
        licenses = [member for member in archive.namelist() if not member.endswith("/")
                    and ".dist-info/" in member
                    and ("/licenses/" in member or Path(member).name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "AUTHORS")))]
        if not licenses:
            raise RuntimeError("No original wheel license found")
        for member in licenses:
            destination = common / "licenses" / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
    parts = []
    with wheel.open("rb") as stream:
        while data := stream.read(CHUNK_BYTES):
            number = len(parts)
            tag = f"core-part-{number:02d}"
            relative = f"core-parts/core.part.{number:03d}"
            target = images / tag / "bundle" / relative
            target.parent.mkdir(parents=True)
            target.write_bytes(data)
            parts.append({"path": relative, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    if len(parts) != 4:
        raise RuntimeError("Expected exactly four core wheel segments")
    manifest = {"schema": 1, "files": [{"name": name, "size": wheel.stat().st_size,
                "sha256": expected, "source": url, "parts": parts}]}
    raw_manifest = (json.dumps(manifest, indent=2) + "\n").encode()
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    (common / "core-manifest.json").write_bytes(raw_manifest)
    # Reuse the verified atomic reconstructor; change only its fixed manifest.
    source = Path(__file__).with_name("extract_bundle.py").read_text()
    assert source.count(EXPECTED_MANIFEST_SHA) == 1
    assert source.count('bundle / "manifest.json"') == 1
    source = source.replace(EXPECTED_MANIFEST_SHA, manifest_sha, 1)
    source = source.replace('bundle / "manifest.json"', 'bundle / "core-manifest.json"', 1)
    (common / "restore_core.py").write_text(source)
    (common / "NOTICE.txt").write_text(
        "Unmodified official fla-core 0.6.0 wheel, split for file transport only.\n"
        "All four segments restore one original wheel, not additional dependencies.\n"
        "Original source/hash: core-manifest.json; original license: licenses/.\n"
        "No OS, Python, model or credentials. Extract files without running containers.\n")
    for number in range(len(parts)):
        context = images / f"core-part-{number:02d}"
        shutil.copytree(common, context / "bundle", dirs_exist_ok=True)
        (context / "Dockerfile").write_text(
            "FROM scratch\n"
            'LABEL org.opencontainers.image.source="https://github.com/zzf2026-svg/temp5"\n'
            'LABEL org.opencontainers.image.description="One small segment of the original FLA core 0.6.0 wheel; file transport only"\n'
            'LABEL org.opencontainers.image.licenses="MIT"\n'
            "COPY bundle/ /bundle/\n"
            'CMD ["/file-transfer-only"]\n')
    print("CORE_PARTS=OK COUNT=4 CHUNK_BYTES=" + str(CHUNK_BYTES), flush=True)
    print("CORE_MANIFEST_SHA256=" + manifest_sha, flush=True)
    print("CORE_RESTORER_SHA256=" + hashlib.sha256(source.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output.resolve())
