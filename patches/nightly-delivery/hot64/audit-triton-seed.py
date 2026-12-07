"""Relate scored-round device binary writes to a verified Triton seed archive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    scored = args.round_root / "hot64/paired/prewarm"
    start = (scored / "before-formal.prom").stat().st_mtime
    stop = (scored / "after-formal.prom").stat().st_mtime
    cache = args.round_root / "service/triton"

    writes = []
    with tarfile.open(args.archive) as archive:
        index = {Path(member.name).as_posix(): member for member in archive if member.isfile()}
        for file in sorted(cache.rglob("*.npubin"), key=lambda path: path.stat().st_mtime):
            timestamp = file.stat().st_mtime
            if not start <= timestamp <= stop:
                continue
            relative = file.relative_to(cache).as_posix()
            original = index.get(relative)
            binary = file.read_bytes()
            identical = False
            if original is not None:
                with archive.extractfile(original) as source:
                    identical = source.read() == binary
            writes.append(dict(kernel=file.name, seconds_from_before_formal=round(timestamp - start, 3),
                               cache_key=file.parent.name, sha256=sha256(binary).hexdigest(),
                               in_seed=original is not None, identical=identical))
    print(json.dumps(dict(seed_files=len(index), seed_device_binaries=sum(
        name.endswith(".npubin") for name in index), scored_device_binary_writes=writes), indent=2))


if __name__ == "__main__":
    main()
