"""Pack the ~3,000 cached API files into one compressed file you can commit, and unpack it.

    python cache_backup.py pack      cache/  ->  cache_backup.json.gz
    python cache_backup.py unpack    cache_backup.json.gz  ->  cache/   (on a new machine)

JSON compresses well, so the backup is usually a small fraction of the cache's size.
Check its size after packing: GitHub rejects files over 100 MB and warns above 50 MB.
"""
import os
import sys
import gzip
import json

import config

BACKUP = "cache_backup.json.gz"


def pack():
    files = {}
    for folder in ["setlistfm", "lastfm"]:
        path = os.path.join(config.CACHE_DIR, folder)
        for name in sorted(os.listdir(path)):
            if name.endswith(".json"):
                with open(os.path.join(path, name)) as f:
                    files[folder + "/" + name] = json.load(f)
    with gzip.open(BACKUP, "wt", encoding="utf-8") as f:
        json.dump(files, f)
    size_mb = os.path.getsize(BACKUP) / 1_000_000
    print(f"Packed {len(files)} files into {BACKUP} ({size_mb:.1f} MB)")
    if size_mb > 50:
        print("Over 50 MB: attach it to a GitHub Release or put it on Google Drive instead of committing it.")


def unpack():
    with gzip.open(BACKUP, "rt", encoding="utf-8") as f:
        files = json.load(f)
    for rel_path, content in files.items():
        full = os.path.join(config.CACHE_DIR, rel_path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as out:
            json.dump(content, out)
    print(f"Restored {len(files)} files into {config.CACHE_DIR}/")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ["pack", "unpack"]:
        print("usage: python cache_backup.py pack | unpack")
    elif sys.argv[1] == "pack":
        pack()
    else:
        unpack()
