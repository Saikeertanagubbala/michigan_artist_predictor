"""All settings for the pipeline in one place."""
import os
import datetime
from dotenv import load_dotenv

load_dotenv()

SETLISTFM_KEY = os.getenv("SETLISTFM_API_KEY")
LASTFM_KEY = os.getenv("LASTFM_API_KEY")

# Years to pull. 2012 only feeds history features.
FIRST_YEAR = 2012
TODAY = datetime.date.today()
LAST_YEAR = TODAY.year

# Each run re-downloads this many recent years, because fans keep adding
# setlists for recent shows. Older years come from the cache.
REFRESH_RECENT_YEARS = 2

# Rules
VISIT_GAP_DAYS = 30          # shows within 30 days of each other = one visit
RETURN_WINDOW_DAYS = 365     # YES if the next visit starts within 365 days
MIN_SONGS_FOR_SET_LENGTH = 5 # fewer songs logged = partial setlist, treated as blank

# Local-act rule
LOCAL_TAGS = ["michigan", "detroit", "grand rapids", "lansing", "ann arbor", "kalamazoo", "flint"]
LOCAL_SHOWS_IN_12_MONTHS = 8

# Time-based split (by visit start date). Test and live move forward on their own:
# any visit whose 12-month window has closed gets a label and joins test.
TRAIN_START = datetime.date(2013, 1, 1)
TRAIN_END = datetime.date(2019, 3, 1)
VALID_START = datetime.date(2022, 1, 1)
VALID_END = datetime.date(2023, 1, 1)

# Features used by both models
NUMERIC = [
    "prior_mi_visits", "months_since_prev_visit", "past_return_rate", "regions_played_before",
    "shows_in_visit", "set_length", "played_venue_before",
    "log_listeners", "plays_per_listener",
]
CATEGORICAL = ["main_region", "season", "top_genre"]
TARGETS = ["returned_12mo", "new_region"]

# Folders
CACHE_DIR = "cache"
DATA_DIR = "data"
MODEL_DIR = "models"
for folder in [os.path.join(CACHE_DIR, "setlistfm"), os.path.join(CACHE_DIR, "lastfm"), DATA_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)
