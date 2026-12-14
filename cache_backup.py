"""Pack the ~2,900 cached setlist.fm pages into one compressed file that is committed to git,
and unpack it on a new machine (the weekly GitHub Actions run does this first).

    python cache_backup.py pack      cache/setlistfm/  ->  cache_backup.json.gz
    python cache_backup.py unpack    cache_backup.json.gz  ->  cache/setlistfm/

Only setlist.fm is packed. cache/musicbrainz/ and cache/geo/ are small and committed directly,
so the weekly run can save the artists and cities it looks up.

Old years never change, so the backup only needs repacking now and then (for example once a
year): the weekly run re-downloads the two most recent years anyway, and any year missing from
the backup is downloaded once. Check the size after packing: GitHub warns above 50 MB.
"""
import os
import sys
import gzip
import json

import config

BACKUP = "cache_backup.json.gz"
FOLDER = "setlistfm"


def pack():
    files = {}
    path = os.path.join(config.CACHE_DIR, FOLDER)
    for name in sorted(os.listdir(path)):
        if name.endswith(".json"):
            with open(os.path.join(path, name)) as f:
                files[FOLDER + "/" + name] = json.load(f)
    with gzip.open(BACKUP, "wt", encoding="utf-8") as f:
        json.dump(files, f)
    size_mb = os.path.getsize(BACKUP) / 1_000_000
    print(f"Packed {len(files)} files into {BACKUP} ({size_mb:.1f} MB)")
    if size_mb > 50:
        print("Over 50 MB: attach it to a GitHub Release or put it on Google Drive instead of committing it.")


def unpack():
    """Restore pages that are missing. Pages already on disk are kept, since they may be newer."""
    with gzip.open(BACKUP, "rt", encoding="utf-8") as f:
        files = json.load(f)
    restored = 0
    for rel_path, content in files.items():
        full = os.path.join(config.CACHE_DIR, rel_path)
        if os.path.exists(full):
            continue
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as out:
            json.dump(content, out)
        restored += 1
    print(f"Restored {restored} of {len(files)} files into {config.CACHE_DIR}/")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ["pack", "unpack"]:
        print("usage: python cache_backup.py pack | unpack")
    elif sys.argv[1] == "pack":
        pack()
    else:
        unpack()
