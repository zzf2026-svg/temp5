"""Fetch unmodified official wheels and prepare a file-only Docker image."""

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen
import zipfile


PINNED = [
    ("causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
     "8e81f8c76435ad31aa41edc6c0c9d26de971a293b190183d2816da71547614d7",
     "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"),
    ("flash_linear_attention-0.6.0-py3-none-any.whl",
     "6dec9735f8454523c13553622e98aff30152dde6586b4ac7d88010fbb7a06b5f",
     "https://files.pythonhosted.org/packages/3c/c1/ad271e49528b06c7032c35e6dca85592f96ef8390e6ce1b803d6b23eae0a/flash_linear_attention-0.6.0-py3-none-any.whl"),
    ("fla_core-0.6.0-py3-none-any.whl",
     "b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd",
     "https://files.pythonhosted.org/packages/23/08/a1a16725117cddded90bb11afed4b31f23d97f7f554775e66af998818ef9/fla_core-0.6.0-py3-none-any.whl"),
]


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def auxiliary_wheels():
    # Small dependency candidates only; the server installer preserves every
    # currently installed non-kernel distribution at its existing version.
    result = []
    for project, version in (("einops", "0.8.1"), ("ninja", "1.13.0"), ("packaging", "25.0")):
        with urlopen(f"https://pypi.org/pypi/{project}/{version}/json", timeout=30) as stream:
            metadata = json.load(stream)
        candidates = [item for item in metadata["urls"] if item["packagetype"] == "bdist_wheel"
                      and (item["filename"].endswith("-py3-none-any.whl")
                           or (project == "ninja" and "manylinux2014_x86_64" in item["filename"]
                               and "-py3-none-" in item["filename"]))]
        if len(candidates) != 1:
            raise RuntimeError(f"Ambiguous compatible auxiliary wheel: {project}")
        item = candidates[0]
        result.append((item["filename"], item["digests"]["sha256"], item["url"]))
    return result


def fetch(name, expected, url, downloads):
    target = downloads / name
    if target.exists():
        if sha256(target) != expected:
            raise RuntimeError("Existing wheel hash mismatch: " + name)
        print("REUSE=" + name, flush=True)
        return target
    part = downloads / (name + ".part")
    print("FETCH=" + name, flush=True)
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                    "--retry", "3", "--retry-all-errors", "--connect-timeout", "20",
                    "--max-time", "1200", "--continue-at", "-", "--output", str(part), url], check=True)
    if sha256(part) != expected:
        raise RuntimeError("Downloaded wheel hash mismatch: " + name)
    part.replace(target)
    print("HASH=OK " + name, flush=True)
    return target


def prepare(root):
    downloads = root / "downloads"
    image = root / "image"
    bundle = image / "bundle"
    downloads.mkdir(parents=True, exist_ok=True)
    if image.exists():
        raise RuntimeError("Image context already exists; use the recorded manifest or a new directory")
    files = PINNED + auxiliary_wheels()
    paths = [(fetch(name, sha, url, downloads), sha, url) for name, sha, url in files]
    (bundle / "wheels").mkdir(parents=True)
    (bundle / "chunks").mkdir()
    (bundle / "licenses").mkdir()
    manifest = {"schema": 1, "target": "cp312-torch2.10-cu12-cxx11abiTRUE-linux_x86_64",
                "chunk_bytes": 16 * 1024 * 1024, "files": []}
    for path, expected, url in paths:
        item = {"name": path.name, "sha256": expected, "size": path.stat().st_size, "source": url}
        if path.name.startswith("causal_conv1d-"):
            parts = []
            with path.open("rb") as stream:
                index = 0
                while data := stream.read(manifest["chunk_bytes"]):
                    relative = f"chunks/conv.part.{index:03d}"
                    (bundle / relative).write_bytes(data)
                    parts.append({"path": relative, "size": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()})
                    index += 1
            item["parts"] = parts
        else:
            item["path"] = "wheels/" + path.name
            shutil.copyfile(path, bundle / item["path"])
        with zipfile.ZipFile(path) as wheel:
            metadata_names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
            if len(metadata_names) != 1:
                raise RuntimeError("Unexpected wheel metadata: " + path.name)
            metadata = BytesParser().parsebytes(wheel.read(metadata_names[0]))
            item["requires_dist"] = metadata.get_all("Requires-Dist", [])
            prefix = metadata_names[0].split("/", 1)[0]
            license_names = [name for name in wheel.namelist() if name.startswith(prefix + "/")
                             and not name.endswith("/")
                             and ("/licenses/" in name or Path(name).name.upper().startswith(("LICENSE", "COPYING", "NOTICE", "AUTHORS")))]
            if not license_names:
                raise RuntimeError("No bundled license found: " + path.name)
            for name in license_names:
                target = bundle / "licenses" / prefix / name.removeprefix(prefix + "/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(wheel.read(name))
        manifest["files"].append(item)
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (bundle / "NOTICE.txt").write_text(
        "Unmodified upstream Python wheels for a fixed Qwen training environment.\n"
        "Original filenames, source URLs, hashes and requirements: manifest.json.\n"
        "Original copyright/license notices: licenses/ and inside each wheel.\n"
        "No Python, PyTorch, CUDA toolkit, model, dataset or credentials are included.\n"
        "This image only transports files; extract without starting a container.\n"
        "Kernel compatibility and GPU training performance remain unverified.\n", encoding="utf-8")
    dockerfile = ["FROM scratch", "ARG SOURCE_REPOSITORY=https://github.com/zzf2026-svg/temp5",
                  'LABEL org.opencontainers.image.source="${SOURCE_REPOSITORY}"',
                  'LABEL org.opencontainers.image.description="Official Qwen kernel wheels; cp312 torch2.10 cu12 ABI TRUE; file transport only"',
                  'LABEL org.opencontainers.image.licenses="BSD-3-Clause AND MIT AND Apache-2.0 AND BSD-2-Clause"']
    # Each big-wheel segment gets its own layer, so completed small layers can
    # be reused when a slow pull is repeated. Final wheel SHA is still checked.
    for part in manifest["files"][0]["parts"]:
        dockerfile.append(f'COPY bundle/{part["path"]} /bundle/{part["path"]}')
    dockerfile += ["COPY bundle/wheels/ /bundle/wheels/", "COPY bundle/licenses/ /bundle/licenses/",
                   "COPY bundle/manifest.json bundle/NOTICE.txt /bundle/", 'CMD ["/file-transfer-only"]']
    (image / "Dockerfile").write_text("\n".join(dockerfile) + "\n", encoding="utf-8")
    print("BUNDLE=OK FILES=" + str(len(files)), flush=True)
    print("CONTEXT=" + str(image), flush=True)
    print("MANIFEST_SHA256=" + sha256(bundle / "manifest.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())
