"""All settings for the pipeline in one place."""
import os
import datetime
from dotenv import load_dotenv

load_dotenv()

SETLISTFM_KEY = os.getenv("SETLISTFM_API_KEY")
# MusicBrainz and OpenStreetMap (geopy) need no key, only an identifying User-Agent
APP_USER_AGENT = "michigan-touring-tracker/1.0"

# Years to pull. 2012 only feeds history features.
FIRST_YEAR = 2012
TODAY = datetime.date.today()
LAST_YEAR = TODAY.year

# Each run re-downloads this many recent years, because fans keep adding
# setlists for recent shows. Older years come from the cache.
REFRESH_RECENT_YEARS = 2

# Rules
VISIT_GAP_DAYS = 6          # shows within 30 days of each other = one visit, modified to be 3
RETURN_WINDOW_DAYS = 365     # YES if the next visit starts within 365 days
MIN_SONGS_FOR_SET_LENGTH = 5 # fewer songs logged = partial setlist, treated as blank

# Local-act rule: this many Michigan shows within any 12 months = local act
LOCAL_SHOWS_IN_12_MONTHS = 6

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
]
CATEGORICAL = ["main_region", "season", "top_genre"]
TARGETS = ["returned_12mo", "new_region"]

# Production checks: step 3 decides whether a retrained model replaces the current one,
# step 4 writes data/alerts.csv, and the app shows the alerts.
MIN_ROC_AUC = 0.60            # a model scoring below this is flagged (0.5 = guessing)
PROMOTE_TOLERANCE = 0.01      # a retrain may score this much below the current model and still replace it
MIN_RESOLVED_FOR_ALERT = 30   # don't judge a prediction date on fewer known answers than this
MAX_YES_RATE_SHIFT = 0.10     # warn if the real YES rate moves this far from the rate the model was tested on

# Folders
CACHE_DIR = "cache"
DATA_DIR = "data"
MODEL_DIR = "models"
for folder in [os.path.join(CACHE_DIR, "setlistfm"), os.path.join(CACHE_DIR, "musicbrainz"), DATA_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)
