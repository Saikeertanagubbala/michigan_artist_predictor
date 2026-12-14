"""Step 1: pull Michigan setlists (setlist.fm) and artist tags (MusicBrainz) into cache/.

Older years come from the cache. The most recent years are re-downloaded every run,
so newly logged shows get picked up. If the daily limit is hit, rerun later:
finished pages are kept.
"""
import os
import json
import time
import math
import requests

import config

SETLIST_URL = "https://api.setlist.fm/rest/1.0/search/setlists"
MB_URL = "https://musicbrainz.org/ws/2/artist/"
MB_CACHE = os.path.join(config.CACHE_DIR, "musicbrainz", "artists.json")


def setlistfm_get(params, cache_name, force=False):
    """force=True re-downloads even if cached (used for recent years). The old page is
    only replaced once the new one arrives, so a rate-limit stop never loses data."""
    cache_path = os.path.join(config.CACHE_DIR, "setlistfm", cache_name + ".json")
    if os.path.exists(cache_path) and not force:
        with open(cache_path) as f:
            return json.load(f)

    headers = {"x-api-key": config.SETLISTFM_KEY, "Accept": "application/json"}
    for attempt in range(4):
        r = requests.get(SETLIST_URL, headers=headers, params=params, timeout=30)
        time.sleep(0.6)
        if r.status_code == 200:
            data = r.json()
            with open(cache_path, "w") as f:
                json.dump(data, f)
            return data
        if r.status_code == 404:
            data = {"setlist": [], "total": 0, "itemsPerPage": 20}
            with open(cache_path, "w") as f:
                json.dump(data, f)
            return data
        if r.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"  429 too many requests, waiting {wait}s")
            time.sleep(wait)
            continue
        print("  error", r.status_code, r.text[:200])
        return None
    print("  still rate limited - probably the daily limit. Rerun later; cached pages are kept.")
    return None


def pull_year(year, force=False):
    """Pull every page for one year. Returns True if the whole year is cached."""
    page = 1
    total_pages = 1
    while page <= total_pages:
        params = {"stateCode": "MI", "countryCode": "US", "year": year, "p": page}
        data = setlistfm_get(params, f"mi_{year}_p{page}", force=force)
        if data is None:
            return False
        if page == 1:
            per_page = data.get("itemsPerPage", 20) or 20
            total_pages = math.ceil(data.get("total", 0) / per_page)
            print(f"  {year}: {data.get('total', 0)} setlists, {total_pages} pages")
        page += 1
    return True


def load_all_setlists():
    """Read every cached page back into one list of setlists."""
    setlists = []
    for year in range(config.FIRST_YEAR, config.LAST_YEAR + 1):
        page = 1
        while True:
            path = os.path.join(config.CACHE_DIR, "setlistfm", f"mi_{year}_p{page}.json")
            if not os.path.exists(path):
                break
            with open(path) as f:
                setlists.extend(json.load(f).get("setlist", []))
            page += 1
    return setlists


def mb_tags(artist):
    """Tag names for one MusicBrainz artist, most-voted first."""
    tags = sorted(artist.get("tags", []), key=lambda t: -t.get("count", 0))
    return [t["name"].lower() for t in tags]


def mb_get(url, params):
    """GET from MusicBrainz at their 1 request/second limit. Returns (status, json or None)."""
    headers = {"User-Agent": config.APP_USER_AGENT, "Accept": "application/json"}
    for attempt in range(4):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=30)
        except requests.RequestException as e:
            print("  MusicBrainz error", e)
            time.sleep(5 * (attempt + 1))
            continue
        time.sleep(1.1)
        if r.status_code in (429, 503):
            time.sleep(5 * (attempt + 1))
            continue
        return r.status_code, (r.json() if r.status_code == 200 else None)
    return None, None


def save_mb_cache(cache):
    with open(MB_CACHE, "w") as f:
        json.dump(cache, f)


def musicbrainz_lookup(mbids, cache):
    """Add {"tags": [...]} for each new MBID to cache. Looks artists up in batches of 50 with
    the search API, then one at a time for any the search missed. Errors are not cached,
    so failed artists are retried next run."""
    mbids = [m for m in mbids if m not in cache]
    for i in range(0, len(mbids), 50):
        batch = mbids[i:i + 50]
        status, data = mb_get(MB_URL, {"query": " OR ".join("arid:" + m for m in batch),
                                       "limit": 100, "fmt": "json"})
        if status != 200:
            print("  MusicBrainz search failed:", status)
            continue
        for a in data.get("artists", []):
            if a["id"] in batch:
                cache[a["id"]] = {"tags": mb_tags(a)}
        if (i // 50) % 20 == 19:
            print(f"  {min(i + 50, len(mbids))} of {len(mbids)} searched")
            save_mb_cache(cache)
    missing = [m for m in mbids if m not in cache]
    if missing:
        print(f"  {len(missing)} not found by search, looking up one at a time")
    for j, m in enumerate(missing, 1):
        if j % 50 == 0:
            print(f"  {j} of {len(missing)} looked up one at a time")
            save_mb_cache(cache)
        status, data = mb_get(MB_URL + m, {"inc": "tags", "fmt": "json"})
        if status == 200:
            cache[m] = {"tags": mb_tags(data)}
        elif status is None:
            print(f"  MusicBrainz kept failing for {m}; it will be retried next run")
        elif status == 404:
            cache[m] = {"tags": []}
    save_mb_cache(cache)


def count_missing_mbid():
    """Count artists (and their setlists) with no MusicBrainz ID. Reads the cache only."""
    setlists = load_all_setlists()
    all_artists, missing_artists = set(), set()
    missing_setlists = 0
    for s in setlists:
        artist = s["artist"]
        mbid = artist.get("mbid")
        all_artists.add(mbid or "name:" + artist["name"].lower())
        if not mbid:
            missing_artists.add(artist["name"].lower())
            missing_setlists += 1
    n_art, n_set = len(all_artists), len(setlists)
    print(f"Artists without MBID:  {len(missing_artists)} of {n_art} "
          f"({100 * len(missing_artists) / max(n_art, 1):.1f}%)")
    print(f"Setlists affected:     {missing_setlists} of {n_set} "
          f"({100 * missing_setlists / max(n_set, 1):.1f}%)")
    return missing_artists


def run(refresh=True):
    print("Step 1: pulling setlists")
    refresh_from = config.LAST_YEAR - config.REFRESH_RECENT_YEARS + 1
    if not refresh:
        refresh_from = config.LAST_YEAR + 1   # use the cache for every year
    for year in range(config.FIRST_YEAR, config.LAST_YEAR + 1):
        # recent years are re-downloaded to catch newly logged setlists
        if not pull_year(year, force=(year >= refresh_from)):
            print(f"Stopped during {year}. Rerun the pipeline later to continue.")
            return False

    print("Step 1: MusicBrainz tags for new artists")
    cache = {}
    if os.path.exists(MB_CACHE):
        with open(MB_CACHE) as f:
            cache = json.load(f)
    mbids = sorted({s["artist"]["mbid"] for s in load_all_setlists() if s["artist"].get("mbid")})
    before = len(cache)
    musicbrainz_lookup(mbids, cache)
    print(f"  {len(cache) - before} new artists looked up, {len(cache)} total cached")
    return True


if __name__ == "__main__":
    import sys
    if "--count-missing-mbid" in sys.argv:
        count_missing_mbid()
    else:
        run()
