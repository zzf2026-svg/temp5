"""Prepare one unchanged official FLA wheel in a file-only image."""

import argparse
import json
from pathlib import Path
import shutil
import zipfile

from prepare_bundle import PINNED, fetch, sha256


def prepare(root):
    image = root / "image"
    if image.exists():
        raise RuntimeError("Image context already exists; use a new output directory")
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    name, expected, url = next(item for item in PINNED if item[0].startswith("flash_linear_attention-"))
    wheel = fetch(name, expected, url, downloads)
    bundle = image / "bundle"
    (bundle / "wheels").mkdir(parents=True)
    shutil.copyfile(wheel, bundle / "wheels" / name)
    with zipfile.ZipFile(wheel) as archive:
        licenses = [name for name in archive.namelist() if not name.endswith("/")
                    and ".dist-info/" in name
                    and ("/licenses/" in name or Path(name).name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "AUTHORS")))]
        if not licenses:
            raise RuntimeError("Missing original wheel license")
        for member in licenses:
            target = bundle / "licenses" / member
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
    manifest = {"schema": 1, "files": [{"name": name, "sha256": expected,
                "size": wheel.stat().st_size, "source": url, "path": "wheels/" + name}]}
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (bundle / "SHA256SUMS").write_text(expected + "  wheels/" + name + "\n", encoding="ascii")
    (bundle / "NOTICE.txt").write_text(
        "One unmodified official flash-linear-attention wheel for file transport.\n"
        "Original source, size and hash: manifest.json; original license: licenses/.\n"
        "No base OS, Python, CUDA, PyTorch, model or credentials are included.\n"
        "Extract /bundle without starting the container. This is not an installation.\n"
        "Other kernel wheels/dependencies and GPU compatibility remain outstanding.\n", encoding="utf-8")
    (image / "Dockerfile").write_text(
        "FROM scratch\n"
        'LABEL org.opencontainers.image.source="https://github.com/zzf2026-svg/temp5"\n'
        'LABEL org.opencontainers.image.description="One official FLA 0.6.0 wheel; file transport only"\n'
        'LABEL org.opencontainers.image.licenses="MIT"\n'
        "COPY bundle/ /bundle/\n"
        'CMD ["/file-transfer-only"]\n', encoding="utf-8")
    print("SINGLE_WHEEL=OK NAME=" + name + " BYTES=" + str(wheel.stat().st_size), flush=True)
    print("WHEEL_SHA256=" + sha256(wheel), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output.resolve())
