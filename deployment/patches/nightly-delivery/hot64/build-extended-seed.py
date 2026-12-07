"""Extend the sealed 143-file seed using the observed DFlash specialization."""

from hashlib import sha256
import gzip
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile


KEY = "MJO2KALUFK5N3T7Q6R6T6BLBNSL4XTAKOXA7KAWTJU5WP4MFXPVA"
ORIGINAL = "0d374a4c3e6b201aa5ee8606d3591003be1504e69aefb63aa845396d56cbd567"
BINARY = "f7d4875c5528e24fb2b42431af4668ba0a3f26a658b330990a5830ea669e908e"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    original, source, reference_a, reference_b, output = map(Path, sys.argv[1:])
    if output.exists() or digest(original) != ORIGINAL:
        raise ValueError("unexpected source archive or destination already exists")
    groups = [path / KEY for path in (source, reference_a, reference_b)]
    primary, *reference = groups
    files = sorted(primary.iterdir())
    if len(files) != 8 or any(not path.is_file() or path.is_symlink() for path in files):
        raise ValueError("unexpected Triton cache group")
    exact = {}
    for path in files:
        checksums = [digest(directory / path.name) for directory in groups]
        exact[path.name] = checksums
        if path.suffix != ".mlirbc" and len(set(checksums)) != 1:
            raise ValueError(f"unexpected cross-run difference in {path.name}")
    if digest(primary / "_prepare_dflash_inputs_kernel.npubin") != BINARY:
        raise ValueError("unexpected DFlash device binary")

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        cache = Path(temporary) / "cache"
        cache.mkdir()
        with tarfile.open(original) as archive:
            for member in archive:
                name = Path(member.name)
                if name.is_absolute() or ".." in name.parts or not (member.isdir() or member.isfile()):
                    raise ValueError(f"invalid cache entry {member.name}")
                archive.extract(member, cache)
        shutil.copytree(primary, cache / KEY)
        entries = sorted(path for path in cache.rglob("*") if path.is_file())
        if len(entries) != 151 or sum(path.suffix == ".npubin" for path in entries) != 31:
            raise ValueError("unexpected cache inventory")

        def normalize(info):
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            return info

        pending = Path(temporary) / "seed.tar.gz"
        with pending.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as payload:
            with tarfile.open(fileobj=payload, mode="w") as archive:
                for path in entries:
                    archive.add(path, arcname=path.relative_to(cache), filter=normalize)
        pending.rename(output)
    print(json.dumps(dict(sha256=digest(output), files=151, device_binaries=31, added_group=KEY,
                          comparisons=exact), indent=2))


if __name__ == "__main__":
    main()
