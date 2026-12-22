"""Write a local-only checksum index of excluded research assets."""

import hashlib
import json
from pathlib import Path

ROOT = Path("ml/artifacts")
DEST = ROOT / "pre-v4-inventory.jsonl"


def inventory():
    count = 0
    size = 0
    temp = DEST.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as stream:
        for item in sorted(ROOT.rglob("*")):
            if item in (DEST, temp) or not item.is_file() or item.is_symlink():
                continue
            with item.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            size += item.stat().st_size
            stream.write(json.dumps(dict(path=item.as_posix(), sha256=digest)) + "\n")
            count += 1
    if count:
        temp.replace(DEST)
    print(count, size)


if __name__ == "__main__":
    inventory()
