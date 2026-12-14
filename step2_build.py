"""Step 2: turn cached setlists into data/shows.csv and data/visits.csv.

One row per visit, with labels, features, split and the local-act flag.
Rebuilt from scratch every run, so new shows and newly closed 12-month
windows are picked up automatically.
"""
import os
import json
import datetime
import statistics
import time
import functools
from collections import Counter

import pandas as pd
from geopy.distance import geodesic
from geopy.geocoders import Photon

import config
from step1_pull import load_all_setlists, MB_CACHE


# ---------- shows ----------

def parse_date(ddmmyyyy):
    d, m, y = ddmmyyyy.split("-")
    return datetime.date(int(y), int(m), int(d))


def count_songs(setlist):
    n = 0
    for one_set in setlist.get("sets", {}).get("set", []):
        for song in one_set.get("song", []):
            if song.get("tape") or not song.get("name"):
                continue
            n += 1
    return n


# Region name -> (place geopy looks up, radius in miles). Checked in this order, so a city
# within 12 miles of Ann Arbor is "Ann Arbor" even though it is also within 40 of Detroit.
REGION_CENTERS = [
    ("Ann Arbor", "Ann Arbor, Michigan, USA", 12),
    ("Lansing", "Lansing, Michigan, USA", 15),
    ("Metro Detroit", "Detroit, Michigan, USA", 40),
    ("West MI & Grand Rapids", "Grand Rapids, Michigan, USA", 65),
]
NORTHERN_MI_LATITUDE = 44.0   # north of this line (roughly Bay City to Ludington) = Northern MI
REGIONS = [r[0] for r in REGION_CENTERS] + ["Northern MI", "Other MI", "Unknown"]
GEO_CACHE = os.path.join(config.CACHE_DIR, "geo", "places.json")


def place_name(city):
    return f"{city}, Michigan, USA"


MICHIGAN_BOX = [(41.69, -90.42), (48.31, -82.12)]   # only accept results inside Michigan


def lookup_place(geocoder, place):
    """One geopy lookup. Returns the location, or None if no town/city in Michigan matches."""
    loc = geocoder.geocode(place, timeout=30, osm_tag="place", bbox=MICHIGAN_BOX)
    if loc is None or loc.raw.get("properties", {}).get("state") not in ("Michigan", "MI"):
        return None
    return loc


def geocode_places(places):
    """{place: (lat, lon) or None} from geopy, using the Photon service (OpenStreetMap data).
    Each place is looked up once, then read from the cache; new cities in later runs are
    looked up as they appear."""
    cache = {}
    if os.path.exists(GEO_CACHE):
        with open(GEO_CACHE) as f:
            cache = json.load(f)
    missing = sorted(set(p for p in places if p not in cache))
    if missing:
        print(f"  geopy: looking up {len(missing)} new places (about {len(missing)} seconds)")
        geocoder = Photon(user_agent=config.APP_USER_AGENT)
        os.makedirs(os.path.dirname(GEO_CACHE), exist_ok=True)
        for i, place in enumerate(missing, 1):
            loc = None
            for attempt in range(4):
                try:
                    loc = lookup_place(geocoder, place)
                    break
                except Exception as e:   # network hiccup or rate limit: wait and retry
                    wait = 30 * (attempt + 1)
                    print(f"  geopy error for {place}: {e} - waiting {wait}s")
                    time.sleep(wait)
            else:
                time.sleep(1.1)
                continue   # never answered: not cached, retried next run
            cache[place] = [loc.latitude, loc.longitude] if loc else None
            time.sleep(1.1)   # stay polite to the free service: about 1 request per second
            if i % 50 == 0:
                with open(GEO_CACHE, "w") as f:
                    json.dump(cache, f, indent=1)
        with open(GEO_CACHE, "w") as f:
            json.dump(cache, f, indent=1)
    return {p: (tuple(cache[p]) if cache.get(p) else None) for p in places}


@functools.lru_cache(maxsize=None)
def region_centers():
    """Center point of each region, geocoded by geopy."""
    found = geocode_places([place for _, place, _ in REGION_CENTERS])
    for place, coords in found.items():
        if coords is None:
            raise ValueError(f"geopy could not find {place}")
    return {name: (found[place], radius) for name, place, radius in REGION_CENTERS}


def region_for(lat, lon):
    if lat is None or lon is None:
        return "Unknown"
    for name, (center, radius) in region_centers().items():
        if geodesic((lat, lon), center).miles <= radius:
            return name
    if lat >= NORTHERN_MI_LATITUDE:
        return "Northern MI"
    return "Other MI"


def print_region_cities(shows, out_path=os.path.join(config.DATA_DIR, "region_cities.csv")):
    """Print every city in each region (with its show count) and save the same list as a CSV."""
    by_region = {}
    source = {}
    for sh in shows:
        by_region.setdefault(sh["region"], Counter())[sh["city"]] += 1
        source[sh["city"]] = sh["coords_from"]
    rows = []
    for region in REGIONS:
        cities = sorted(by_region.get(region, Counter()).items(), key=lambda kv: (-kv[1], kv[0]))
        print()
        print(f"{region}: {len(cities)} cities, {sum(n for _, n in cities)} shows")
        for city, n in cities:
            flag = "" if source[city] == "geopy" else "   <- geopy couldn't find it, used setlist.fm coords"
            print(f"    {city} ({n}){flag}")
            rows.append({"region": region, "city": city, "shows": n, "coords_from": source[city]})
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print()
    print(f"Saved to {out_path}")


def build_shows(raw_setlists):
    # Locate every city by name with geopy. setlist.fm's own coordinates are sometimes far off
    # (it put Wyandotte in the Upper Peninsula), so they are only a fallback.
    city_names = set()
    for s in raw_setlists:
        city = s.get("venue", {}).get("city", {})
        if city.get("stateCode") == "MI" and city.get("name"):
            city_names.add(city["name"])
    city_coords = geocode_places([place_name(c) for c in city_names])

    shows = []
    seen_ids = set()
    for s in raw_setlists:
        if s["id"] in seen_ids:
            continue
        seen_ids.add(s["id"])
        venue = s.get("venue", {})
        city = venue.get("city", {})
        if city.get("stateCode") != "MI":
            continue
        found = city_coords.get(place_name(city.get("name", "")))
        lat, lon = found if found else (city.get("coords", {}).get("lat"), city.get("coords", {}).get("long"))
        artist = s["artist"]
        mbid = artist.get("mbid") or ""
        shows.append({
            "setlist_id": s["id"],
            # Artists are keyed by MusicBrainz ID, so two bands with the same name stay separate.
            # Only artists with no MBID fall back to their name.
            "artist_key": mbid if mbid else "name:" + artist["name"].lower(),
            "artist_mbid": mbid,
            "artist_name": artist["name"],
            "date": parse_date(s["eventDate"]),
            "venue_id": venue.get("id", ""),
            "venue_name": venue.get("name", ""),
            "city": city.get("name", ""),
            "lat": lat,
            "lon": lon,
            "coords_from": "geopy" if found else "setlist.fm",
            "region": region_for(lat, lon),
            "n_songs": count_songs(s),
        })
    return shows


def check_name_collisions(shows):
    """Warn about names shared by more than one artist key."""
    keys_by_name = {}
    for sh in shows:
        keys_by_name.setdefault(sh["artist_name"].lower(), set()).add(sh["artist_key"])
    shared = {}
    for name, keys in keys_by_name.items():
        if len(keys) > 1:
            shared[name] = sorted(keys)
    no_mbid = set()
    for sh in shows:
        if not sh["artist_mbid"]:
            no_mbid.add(sh["artist_key"])
    print(f"  Names shared by more than one artist: {len(shared)}")
    for name in sorted(shared)[:10]:
        print(f"    {name}: {shared[name]}")
    print(f"  Artists with no MusicBrainz ID (keyed by name, could merge): {len(no_mbid)}")
    return shared


# ---------- visits and labels ----------

def make_visit(artist_key, show_list):
    regions = [sh["region"] for sh in show_list]
    counts = Counter(regions)
    top = max(counts.values())
    main_region = None
    for r in regions:   # ties go to the earliest show's region
        if counts[r] == top:
            main_region = r
            break
    songs = [sh["n_songs"] for sh in show_list if sh["n_songs"] >= config.MIN_SONGS_FOR_SET_LENGTH]
    return {
        "artist_key": artist_key,
        "artist_name": show_list[0]["artist_name"],
        "start": show_list[0]["date"],
        "end": show_list[-1]["date"],
        "n_shows": len(show_list),
        "cities": sorted(set(sh["city"] for sh in show_list)),
        "venue_ids": sorted(set(sh["venue_id"] for sh in show_list)),
        "venue_names": sorted(set(sh["venue_name"] for sh in show_list)),
        "main_region": main_region,
        "set_length": statistics.median(songs) if songs else None,
    }


def build_visits(shows):
    shows_by_artist = {}
    for sh in shows:
        shows_by_artist.setdefault(sh["artist_key"], []).append(sh)

    visits_by_artist = {}
    for artist_key, artist_shows in shows_by_artist.items():
        artist_shows.sort(key=lambda sh: sh["date"])
        visit_list = []
        current = [artist_shows[0]]
        for sh in artist_shows[1:]:
            if (sh["date"] - current[-1]["date"]).days <= config.VISIT_GAP_DAYS:
                current.append(sh)
            else:
                visit_list.append(make_visit(artist_key, current))
                current = [sh]
        visit_list.append(make_visit(artist_key, current))

        # labels look forward to the next visit
        for i, v in enumerate(visit_list):
            nxt = visit_list[i + 1] if i + 1 < len(visit_list) else None
            window_closed = v["end"] + datetime.timedelta(days=config.RETURN_WINDOW_DAYS) <= config.TODAY
            if nxt is not None and (nxt["start"] - v["end"]).days <= config.RETURN_WINDOW_DAYS:
                v["returned_12mo"] = 1
                v["new_region"] = 1 if nxt["main_region"] != v["main_region"] else 0
            elif window_closed:
                v["returned_12mo"] = 0
                v["new_region"] = None
            else:
                v["returned_12mo"] = None   # live: answer not known yet
                v["new_region"] = None
        visits_by_artist[artist_key] = visit_list
    return shows_by_artist, visits_by_artist


# ---------- local-act flag ----------

def find_local_artists(shows_by_artist):
    local_reason = {}
    for artist_key, artist_shows in shows_by_artist.items():
        dates = [sh["date"] for sh in artist_shows]   # already sorted
        busiest = 0
        first = 0
        for last in range(len(dates)):
            while (dates[last] - dates[first]).days > 365:
                first += 1
            if last - first + 1 > busiest:
                busiest = last - first + 1
        if busiest >= config.LOCAL_SHOWS_IN_12_MONTHS:
            local_reason[artist_key] = f"{busiest} MI shows in 12 months"
    return local_reason


# ---------- features ----------

GENRE_BUCKETS = [
    ("hip-hop/rap", ["hip-hop", "hip hop", "rap", "trap"]),
    ("r&b/soul", ["rnb", "r&b", "soul", "neo-soul"]),
    ("electronic", ["electronic", "edm", "house", "techno", "dubstep", "dance"]),
    ("metal/hardcore", ["metal", "hardcore", "metalcore", "deathcore", "screamo"]),
    ("punk/emo", ["punk", "emo", "pop punk", "ska"]),
    ("country/folk", ["country", "folk", "americana", "bluegrass"]),
    ("indie/alt", ["indie", "alternative", "shoegaze", "dream pop", "bedroom pop"]),
    ("pop", ["pop"]),
    ("rock", ["rock", "classic rock", "hard rock"]),
    ("jazz/blues", ["jazz", "blues"]),
]

SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def genre_bucket(tags):
    for tag in tags:
        for bucket, words in GENRE_BUCKETS:
            for w in words:
                if w in tag:
                    return bucket
    return "other/unknown"


def split_for(v):
    if v["returned_12mo"] is None:
        return "live"
    start = v["start"]
    if config.TRAIN_START <= start < config.TRAIN_END:
        return "train"
    if config.VALID_START <= start < config.VALID_END:
        return "valid"
    if start >= config.VALID_END:
        return "test"
    return "history_only"   # 2012 or the COVID gap


def build_rows(visits_by_artist, artist_info, local_reason):
    rows = []
    for artist_key, visit_list in visits_by_artist.items():
        # genre comes from this exact MusicBrainz ID's tags, never from a same-name artist
        genre = genre_bucket(artist_info.get(artist_key, {}).get("tags", []))
        for i, v in enumerate(visit_list):
            prior = visit_list[:i]   # only earlier visits feed features
            months_since = None
            if prior:
                months_since = round((v["start"] - prior[-1]["end"]).days / 30.44, 1)
            regions_before = set()
            venues_before = set()
            past_labels = []
            for p in prior:
                regions_before.add(p["main_region"])
                for vid in p["venue_ids"]:
                    venues_before.add(vid)
                if p["returned_12mo"] is not None:
                    past_labels.append(p["returned_12mo"])
            played_before = 0
            for vid in v["venue_ids"]:
                if vid in venues_before:
                    played_before = 1
            rows.append({
                "artist_key": artist_key,
                "artist_name": v["artist_name"],
                "visit_num": i + 1,
                "start": v["start"].isoformat(),
                "end": v["end"].isoformat(),
                "cities": ", ".join(v["cities"]),
                "venues": ", ".join(v["venue_names"]),
                "split": split_for(v),
                "is_local": 1 if artist_key in local_reason else 0,
                "local_reason": local_reason.get(artist_key, ""),
                "returned_12mo": v["returned_12mo"],
                "new_region": v["new_region"],
                "prior_mi_visits": len(prior),
                "months_since_prev_visit": months_since,
                "past_return_rate": round(sum(past_labels) / len(past_labels), 2) if past_labels else None,
                "regions_played_before": len(regions_before),
                "main_region": v["main_region"],
                "shows_in_visit": v["n_shows"],
                "set_length": v["set_length"],
                "played_venue_before": played_before,
                "season": SEASON_OF_MONTH[v["start"].month],
                "top_genre": genre,
            })
    return rows


# ---------- checks ----------

def run_checks(visits_by_artist, rows):
    problems = 0
    for artist_key, visit_list in visits_by_artist.items():
        for i in range(1, len(visit_list)):
            if (visit_list[i]["start"] - visit_list[i - 1]["end"]).days <= config.VISIT_GAP_DAYS:
                problems += 1
    for r in rows:
        if r["prior_mi_visits"] == 0 and (r["months_since_prev_visit"] is not None or r["past_return_rate"] is not None):
            problems += 1
        if r["returned_12mo"] != 1 and r["new_region"] is not None:
            problems += 1
    print(f"  Leakage/grouping checks: {problems} problems")
    if problems > 0:
        raise ValueError("Data checks failed - see step2_build.run_checks")


def run():
    print("Step 2: building shows and visits")
    raw = load_all_setlists()
    shows = build_shows(raw)
    print(f"  {len(shows)} Michigan shows, {len(set(sh['artist_key'] for sh in shows))} artists")
    check_name_collisions(shows)

    artist_info = {}
    if os.path.exists(MB_CACHE):
        with open(MB_CACHE) as f:
            artist_info = json.load(f)

    shows_by_artist, visits_by_artist = build_visits(shows)
    local_reason = find_local_artists(shows_by_artist)
    rows = build_rows(visits_by_artist, artist_info, local_reason)
    run_checks(visits_by_artist, rows)

    pd.DataFrame(shows).to_csv(os.path.join(config.DATA_DIR, "shows.csv"), index=False)
    visits = pd.DataFrame(rows)
    visits.to_csv(os.path.join(config.DATA_DIR, "visits.csv"), index=False)
    print(f"  {len(visits)} visits saved; {len(local_reason)} local artists flagged")
    print(visits.groupby(["is_local", "split"]).size().unstack(fill_value=0))
    return visits


if __name__ == "__main__":
    import sys
    if "--regions" in sys.argv:
        print_region_cities(build_shows(load_all_setlists()))
    else:
        run()
