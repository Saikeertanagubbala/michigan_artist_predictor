# Michigan Comeback Predictor: pipeline

The data-build and modeling notebooks, as scripts you rerun with one command. Every run
picks up newly logged shows, relabels visits whose 12-month window has closed, retrains
and writes the files the Streamlit app reads.

## Setup
1. Copy these files into your project folder, the one that already has `cache/` and `.env`.
   The pipeline reuses your cached pages, so your past pull isn't repeated.
2. `pip install -r requirements.txt`
3. `.env` needs `SETLISTFM_API_KEY`. MusicBrainz (used for genre tags) needs no key.

## Run
```
python run_pipeline.py              # pull new data, rebuild, retrain, predict
python run_pipeline.py --no-pull    # rebuild everything from the cache (no API calls)
python run_pipeline.py --no-train   # keep the saved models, just rebuild and predict
```
## Weekly automation (GitHub Actions)
`.github/workflows/weekly-pipeline.yml` runs every Monday (or on demand from the Actions tab):
1. builds the pipeline container from `Dockerfile.pipeline`
2. inside it, restores old setlist.fm pages from `cache_backup.json.gz`, then runs `run_pipeline.py`
   (re-downloads the 2 most recent years, rebuilds, retrains, promotion check, predictions, alerts)
3. uploads the MLflow history as a downloadable artifact of the run
4. commits `data/`, `models/`, `cache/musicbrainz/` and `cache/geo/` back to the repo

Streamlit Community Cloud redeploys the app when that commit lands. The only secret is
`SETLISTFM_API_KEY` (repo Settings -> Secrets and variables -> Actions).

`Dockerfile` (the app image) is not used by Streamlit Community Cloud, which installs
`requirements.txt` itself; it runs the same app anywhere Docker is available.

## Steps
| File | What it does | Writes |
|---|---|---|
| `config.py` | All settings: years, rules, split dates, features | - |
| `step1_pull.py` | Pulls Michigan setlists by year (re-downloads the 2 most recent years so new setlists appear) and looks up genre tags for new artists on MusicBrainz, by MusicBrainz ID | `cache/` |
| `step2_build.py` | Shows, then regions, visits, labels, features, the local flag and leakage checks (the run stops if any fail) | `data/shows.csv`, `data/visits.csv` |
| `step3_train.py` | Trains both targets on touring acts, picks the winner on validation, scores on test against a baseline | `models/*.joblib`, `models/registry.json`, MLflow runs |
| `step4_predict.py` | Scores live visits and builds the local-artist view and monitoring files | `data/predictions_touring.csv`, `data/local_artists.csv`, `data/prediction_log.csv`, `data/monitoring.csv` |

## App
```
streamlit run app.py
```
- **Header:** pick an artist (same-name artists show their visit count so you can tell them apart).
  Touring acts get both probabilities plus a **"Why these probabilities?"** table: for each feature,
  how many points it moves the probability compared with a typical touring visit. Local acts get an
  activity summary instead.
- **Tabs:** Touring Comebacks (venues/promoters), Local Talent Radar (radio), Model & Monitoring,
  What-If Simulator.

## Docker
After the pipeline has produced `data/` and `models/`:
```
docker build -t mi-comeback .
docker run -p 8501:8501 mi-comeback
```
Then open http://localhost:8501. The image holds only the app, `data/` and `models/`, not the cache.

## The cache and GitHub
Don't commit `cache/` (it's in `.gitignore`). Commit `data/`, `models/` and the code: that's
everything the app and Docker need. To back up the raw pulls, or move them to another computer:
```
python cache_backup.py pack      # cache/ -> cache_backup.json.gz (one file)
python cache_backup.py unpack    # restores cache/ from it
```
If `cache_backup.json.gz` is under 50 MB, commit it. If it's bigger, attach it to a GitHub Release
(Releases > Draft a new release > attach file) or put it on Google Drive.

## Two user views
- **Venue / promoter (touring acts):** `predictions_touring.csv` has each touring artist's latest
  Michigan visit with `prob_returned_12mo` and `prob_new_region`.
- **Radio / local talent:** `local_artists.csv` has local acts ranked by Michigan shows in the last
  12 months, the change from the year before, and the regions they reached. This view is
  descriptive, with no model: a local act's "return" is almost always yes.

## Split
Split by visit start date, oldest to newest, so the model learns from the past and is tested on the future.

| Split | Visits | Purpose |
|---|---|---|
| train | Jan 2013 – Feb 2019 | Fit the models |
| history_only | 2012, Mar 2019 – 2021 | Feeds history features only (COVID distorts the labels) |
| valid | 2022 | Choose between logistic regression and XGBoost |
| test | 2023 until the 12-month window closes | Final reported scores, which grow every run as windows close |
| live | Last 12 months | No label yet: what the app predicts |

## Same-name artists
Artists are keyed by MusicBrainz ID (`artist_key` in `step2_build.build_shows`), so two bands
with the same name stay separate. Only artists with no MusicBrainz ID fall back to their name.
`check_name_collisions` prints every name used by more than one artist on each run. In the app,
when a typed name matches more than one `artist_key`, show a dropdown.

## Monitoring
Each run appends its live predictions to `prediction_log.csv`. On later runs, predictions whose
12-month window has closed are matched to what actually happened and scored in `monitoring.csv`
(accuracy, average predicted vs. actual YES rate, per run date). That's the input for the
monitoring dashboard.
