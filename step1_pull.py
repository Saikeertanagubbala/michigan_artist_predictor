"""Step 1: pull Michigan setlists (setlist.fm) and artist info (Last.fm) into cache/.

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
LASTFM_URL = "https://ws.audioscrobbler.com/2.0/"
LASTFM_CACHE = os.path.join(config.CACHE_DIR, "lastfm", "artists.json")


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


def lastfm_lookup(mbid, name, cache):
    key = mbid if mbid else "name:" + name.lower()
    if key in cache:
        return cache[key]

    result = {"listeners": None, "playcount": None, "tags": []}
    tries = []
    if mbid:
        tries.append({"mbid": mbid})
    tries.append({"artist": name, "autocorrect": 1})
    for extra in tries:
        params = {"method": "artist.getinfo", "api_key": config.LASTFM_KEY, "format": "json"}
        params.update(extra)
        try:
            r = requests.get(LASTFM_URL, params=params, timeout=30)
            time.sleep(0.25)
            data = r.json()
        except Exception as e:
            print("  Last.fm error for", name, e)
            continue
        if "artist" not in data:
            continue
        a = data["artist"]
        stats = a.get("stats", {})
        tag_list = a.get("tags", {}).get("tag", [])
        if isinstance(tag_list, dict):
            tag_list = [tag_list]
        result = {
            "listeners": int(stats.get("listeners", 0)),
            "playcount": int(stats.get("playcount", 0)),
            "tags": [t["name"].lower() for t in tag_list],
        }
        break
    cache[key] = result
    return result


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

    print("Step 1: Last.fm lookups for new artists")
    cache = {}
    if os.path.exists(LASTFM_CACHE):
        with open(LASTFM_CACHE) as f:
            cache = json.load(f)
    seen = set()
    count = 0
    for s in load_all_setlists():
        artist = s["artist"]
        key = artist.get("mbid") or "name:" + artist["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        if key not in cache:
            lastfm_lookup(artist.get("mbid") or "", artist["name"], cache)
            count += 1
            if count % 200 == 0:
                print(" ", count, "new artists looked up")
                with open(LASTFM_CACHE, "w") as f:
                    json.dump(cache, f)
    with open(LASTFM_CACHE, "w") as f:
        json.dump(cache, f)
    print(f"  {count} new artists looked up, {len(cache)} total cached")
    return True


if __name__ == "__main__":
    run()
