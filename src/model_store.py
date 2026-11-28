"""Assemble or check a named inference release against its versioned file hashes."""

import argparse
import errno
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .admission import file_hash

MODELS = Path(__file__).resolve().parents[1] / "models"


def release_manifest(release):
    if Path(release).name != release:
        raise ValueError("Expected a release name from models/")
    manifest = json.loads((MODELS / f"{release}.json").read_text())
    files = manifest["files"]
    if not files or any(
        not Path(name).name or Path(name).is_absolute() or ".." in Path(name).parts
        for name in files
    ):
        raise ValueError(f"Invalid bundle paths in {release}")
    return manifest


def verify_release(release, directory):
    files = release_manifest(release)["files"]
    for name, spec in files.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing release file: {path}")
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    present = {
        str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()
    }
    extra = present - files.keys()
    if extra:
        raise ValueError(f"Unexpected release files: {', '.join(sorted(extra))}")


def prepare_release(release, directory, *, download=False):
    if directory.exists():
        verify_release(release, directory)
        return
    manifest = release_manifest(release)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=directory.parent) as staging:
        bundle = Path(staging) / "weights"
        for name, spec in manifest["files"].items():
            if not download and "source" in spec:
                source = MODELS.parent / spec["source"]
            else:
                from huggingface_hub import hf_hub_download

                hub = manifest.get("hub_sources", {}).get(spec.get("hub"), spec)
                if "repo_id" not in hub:
                    raise ValueError(f"No public download configured for {release}/{name}")
                source = hf_hub_download(
                    hub["repo_id"],
                    spec.get("filename", Path(name).name),
                    revision=hub["revision"],
                    local_files_only=not download,
                    token=False,
                )
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        verify_release(release, bundle)
        try:
            bundle.rename(directory)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_release(release, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "prepare", "verify"])
    parser.add_argument("release", choices=sorted(p.stem for p in MODELS.glob("*.json")))
    parser.add_argument("--directory", type=Path, help="Exact bundle directory")
    args = parser.parse_args()
    directory = args.directory or MODELS / "weights" / args.release
    try:
        if args.command == "verify":
            verify_release(args.release, directory)
        else:
            prepare_release(args.release, directory, download=args.command == "download")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {args.release} in {directory}")
