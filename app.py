import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Michigan Comeback Predictor",
    page_icon="🎸",
    layout="wide",
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")

REGIONS = [
    "Metro Detroit",
    "West MI & Grand Rapids",
    "Ann Arbor",
    "Lansing",
    "Northern MI",
    "Other MI",
]
SEASONS = ["winter", "spring", "summer", "fall"]
GENRES = [
    "indie/alt",
    "rock",
    "pop",
    "metal/hardcore",
    "punk/emo",
    "country/folk",
    "hip-hop/rap",
    "r&b/soul",
    "electronic",
    "jazz/blues",
    "other/unknown",
]
DEFAULT_FEATURES = [
    "prior_mi_visits",
    "months_since_prev_visit",
    "past_return_rate",
    "regions_played_before",
    "shows_in_visit",
    "set_length",
    "played_venue_before",
    "main_region",
    "season",
    "top_genre",
]
CATEGORICAL_COLS = {"main_region", "season", "top_genre"}


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Read the files written by run_pipeline.py (step 2 and step 4)."""
    visits_path = DATA_DIR / "visits.csv"
    live_path = DATA_DIR / "predictions_touring.csv"
    if not live_path.exists():
        live_path = DATA_DIR / "live_predictions.csv"   # older notebook output
    shows_path = DATA_DIR / "shows.csv"

    if not visits_path.exists() or not live_path.exists():
        st.error("Missing data files. Run `python run_pipeline.py` first.")
        st.stop()

    visits_df = pd.read_csv(visits_path)
    live_df = pd.read_csv(live_path)
    shows_df = pd.read_csv(shows_path) if shows_path.exists() else None

    # Attach genre and local flag from visits.csv (a visit = artist_key + start date)
    if "artist_key" in live_df.columns:
        join_keys = ["artist_key", "start"]
    else:
        join_keys = ["artist_name", "start", "end", "main_region"]
    extra_cols = [c for c in ["artist_key", "is_local", "top_genre"] if c not in live_df.columns and c in visits_df.columns]
    if extra_cols:
        meta = visits_df[join_keys + extra_cols].drop_duplicates(subset=join_keys)
        live_df = live_df.merge(meta, on=join_keys, how="left")

    if "is_local" not in live_df.columns:
        live_df["is_local"] = 0
    live_df["is_local"] = live_df["is_local"].fillna(0).astype(int)
    if "top_genre" not in live_df.columns:
        live_df["top_genre"] = "other/unknown"
    live_df["top_genre"] = live_df["top_genre"].fillna("other/unknown").astype(str)

    local_path = DATA_DIR / "local_artists.csv"
    local_df = pd.read_csv(local_path) if local_path.exists() else None
    monitor_path = DATA_DIR / "monitoring.csv"
    monitor_df = pd.read_csv(monitor_path) if monitor_path.exists() else None
    alerts_path = DATA_DIR / "alerts.csv"
    alerts_df = pd.read_csv(alerts_path) if alerts_path.exists() else None

    return visits_df, live_df, shows_df, local_df, monitor_df, alerts_df


@st.cache_resource
def load_models():
    """Models from models/; info from the latest *promoted* registry.json entry per target
    (a retrain that failed the promotion check is in the history but is not the model in use)."""
    models, infos, history = {}, {}, []
    registry_path = MODELS_DIR / "registry.json"
    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        for entry in history:   # later entries overwrite earlier ones
            if entry.get("promoted", True):
                infos[entry["target"]] = entry
    for target in ["returned_12mo", "new_region"]:
        m_path = MODELS_DIR / f"{target}.joblib"
        i_path = MODELS_DIR / f"{target}_info.json"   # older notebook output
        if m_path.exists():
            models[target] = joblib.load(m_path)
        if target not in infos and i_path.exists():
            with open(i_path, "r", encoding="utf-8") as f:
                infos[target] = json.load(f)
    return models, infos, history


# ---------------------------------------------------------------------------
# "Why this probability?" — one-at-a-time comparison against a typical visit
# ---------------------------------------------------------------------------
@st.cache_data
def typical_visit(visits_df: pd.DataFrame):
    """The median / most common value of each feature among training visits of touring acts."""
    train = visits_df[(visits_df["split"] == "train") & (visits_df.get("is_local", 0) == 0)]
    if len(train) == 0:
        train = visits_df
    typical = {}
    for f in DEFAULT_FEATURES:
        if f not in train.columns:
            continue
        if f in CATEGORICAL_COLS:
            typical[f] = str(train[f].mode().iloc[0])
        else:
            typical[f] = float(train[f].median())
    return typical


def describe_feature(f, v):
    """Plain-words version of a feature value."""
    if f in CATEGORICAL_COLS:
        names = {"main_region": "Played in", "season": "Season:", "top_genre": "Genre:"}
        return f"{names[f]} {v}"
    if pd.isna(v):
        blanks = {
            "months_since_prev_visit": "First Michigan visit (no previous gap)",
            "past_return_rate": "No earlier visits to learn a return habit from",
            "set_length": "Setlist not fully logged",
        }
        return blanks.get(f, f"{f}: unknown")
    if f == "prior_mi_visits":
        return f"{int(v)} earlier Michigan visit(s)"
    if f == "months_since_prev_visit":
        return f"{v:.0f} months since the previous visit"
    if f == "past_return_rate":
        return f"Came back within a year after {v * 100:.0f}% of earlier visits"
    if f == "regions_played_before":
        return f"Played {int(v)} different region(s) before"
    if f == "shows_in_visit":
        return f"{int(v)} show(s) in this visit"
    if f == "set_length":
        return f"{v:.0f} songs per show"
    if f == "played_venue_before":
        return "Repeat booking at the same venue" if v == 1 else "New venue for this artist"
    return f"{f}: {v}"


HIDDEN_FROM_EXPLANATION = {"top_genre"}


def explain_prediction(model, row: dict, features: list, typical: dict):
    """For each feature: how many points the probability drops (or rises) if that one
    feature were swapped for a typical visit's value. Positive = pushes toward YES."""
    def predict(values):
        X = pd.DataFrame([{k: values.get(k, np.nan) for k in features}])
        for col in CATEGORICAL_COLS:
            if col in X.columns:
                X[col] = X[col].astype(str)
        return float(model.predict_proba(X)[0, 1])

    base = predict(row)
    effects = []
    for f in features:
        # genre stays in the model but is not listed: ~4 in 10 artists have no MusicBrainz genre,
        # so the "typical" genre is other/unknown, which is not a meaningful comparison
        if f not in typical or f in HIDDEN_FROM_EXPLANATION:
            continue
        swapped = dict(row)
        swapped[f] = typical[f]
        effect = base - predict(swapped)
        effects.append({"Factor": describe_feature(f, row.get(f)), "Effect (pts)": round(effect * 100, 1)})
    effects.sort(key=lambda e: abs(e["Effect (pts)"]), reverse=True)
    return base, effects


@st.cache_data
def build_artist_directory(visits_df: pd.DataFrame):
    summary = (
        visits_df.groupby(["artist_key", "artist_name"], as_index=False)
        .agg(
            total_visits=("visit_num", "count"),
            last_visit=("start", "max"),
            has_live=("split", lambda s: int((s == "live").any())),
        )
    )
    name_counts = summary["artist_name"].value_counts()

    def make_label(row):
        if name_counts[row["artist_name"]] > 1:
            return f"{row['artist_name']} ({row['total_visits']} visits)"
        return row["artist_name"]

    summary["label"] = summary.apply(make_label, axis=1)
    return summary.sort_values(
        by=["has_live", "total_visits", "artist_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def fmt_pct(val):
    return "N/A" if pd.isna(val) else f"{val * 100:.0f}%"


def likelihood_tag(prob):
    """Label for one predicted probability, using fixed cutoffs (not a comparison with other artists)."""
    if pd.isna(prob):
        return ""
    if prob >= 0.65:
        return "High (65% or more)"
    if prob >= 0.35:
        return "Moderate (35–64%)"
    return "Low (under 35%)"


PROB_HELP = ("The model's predicted probability for this artist's most recent Michigan visit, based on "
             "that visit and the artist's own Michigan history. It is not a comparison with other artists. "
             "Low = under 35%, Moderate = 35–64%, High = 65% or more.")


# ---------------------------------------------------------------------------
# Load Data & Models
# ---------------------------------------------------------------------------
visits_df, live_df, shows_df, local_df, monitor_df, alerts_df = load_data()
models, infos, registry_history = load_models()
directory = build_artist_directory(visits_df)
typical = typical_visit(visits_df)

# ---------------------------------------------------------------------------
# 1. Header & Artist Search
# ---------------------------------------------------------------------------
title_col, search_col = st.columns([1.4, 1.0], vertical_alignment="bottom")

with title_col:
    st.title("🎸 Michigan Comeback Predictor")
    st.caption("Will an artist return to Michigan within 12 months — and play a new region?")

with search_col:
    labels = directory["label"].tolist()
    default_idx = 0
    for name in ["The Neighbourhood", "Wallows", "The Weeknd"]:
        if name in labels:
            default_idx = labels.index(name)
            break
    selected_label = st.selectbox("Select an artist", options=labels, index=default_idx)

# Production-check banner: details are on the Model & Monitoring tab
if alerts_df is not None and len(alerts_df) > 0:
    n_err = int((alerts_df["level"] == "error").sum())
    n_warn = len(alerts_df) - n_err
    summary = f"Model health: {n_err} error(s), {n_warn} warning(s). See the **Model & Monitoring** tab."
    (st.error if n_err else st.warning)(summary, icon="🚨" if n_err else "⚠️")

selected = directory.loc[directory["label"] == selected_label].iloc[0]
artist_key = selected["artist_key"]
artist_name = selected["artist_name"]

artist_visits = (
    visits_df[visits_df["artist_key"] == artist_key]
    .sort_values("start", ascending=False)
    .reset_index(drop=True)
)
latest = artist_visits.iloc[0]

if "artist_key" in live_df.columns:
    artist_live = live_df[live_df["artist_key"] == artist_key]
else:
    artist_live = live_df[live_df["artist_name"] == artist_name]

# ---------------------------------------------------------------------------
# 2. Instant Prediction Result (Above the Fold)
# ---------------------------------------------------------------------------
st.divider()

is_local = int(latest.get("is_local", 0))
tag_text = "🏠 MI Local" if is_local == 1 else "🚐 Touring Act"
genre_text = str(latest.get("top_genre", "other/unknown"))

st.markdown(f"### {artist_name}  `{genre_text}`  `{tag_text}`")

if is_local == 1:
    # Local acts aren't scored by the model: they play Michigan constantly
    st.info(f"Michigan-based artist ({latest.get('local_reason', '')}). Local acts play here regularly, "
            "so they get an activity summary instead of a comeback probability.")
    local_row = None
    if local_df is not None and "artist_key" in local_df.columns:
        match = local_df[local_df["artist_key"] == artist_key]
        if len(match) > 0:
            local_row = match.iloc[0]
    c1, c2, c3 = st.columns(3)
    if local_row is not None:
        c1.metric("MI Shows (last 12 months)", int(local_row["shows_last_12mo"]),
                  delta=f"{int(local_row['change_vs_prev_year']):+d} vs previous year")
        c2.metric("Regions Reached (last 12 months)", int(local_row["n_regions_last_12mo"]),
                  delta=str(local_row["regions_last_12mo"]) if pd.notna(local_row["regions_last_12mo"]) else "", delta_color="off",
                  delta_arrow="off")
        c3.metric("Last Show", str(local_row["last_show"]), delta=f"{local_row['last_venue']}, {local_row['last_city']}",
                  delta_color="off", delta_arrow="off")
    else:
        c1.metric("Michigan Visits", len(artist_visits))
        c3.metric("Last Visit", str(latest["start"]), delta=f"{latest['cities']} ({latest['main_region']})",
              delta_color="off", delta_arrow="off")

elif len(artist_live) > 0:
    live_row = artist_live.sort_values("start", ascending=False).iloc[0]
    p_ret = float(live_row.get("prob_returned_12mo", np.nan))
    p_reg = float(live_row.get("prob_new_region", np.nan))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Return in 12 Months", fmt_pct(p_ret), delta=likelihood_tag(p_ret), delta_color="off",
                  delta_arrow="off", help=PROB_HELP)
        if pd.notna(p_ret):
            st.progress(min(max(p_ret, 0.0), 1.0))
    with c2:
        st.metric("New MI Region (if returning)", fmt_pct(p_reg), delta=likelihood_tag(p_reg), delta_color="off",
                  delta_arrow="off", help=PROB_HELP)
        if pd.notna(p_reg):
            st.progress(min(max(p_reg, 0.0), 1.0))
    with c3:
        st.metric("Last Visit", str(live_row["start"]), delta=f"{live_row['cities']} ({live_row['main_region']})",
                  delta_color="off", delta_arrow="off")
    st.caption("Both percentages are the model's predicted probability for this artist's most recent Michigan "
               "visit, not a comparison with other artists. Low = under 35%, Moderate = 35–64%, High = 65% or more.")

    # Why this probability? Use this visit's features from visits.csv
    visit_match = artist_visits[artist_visits["start"] == live_row["start"]]
    if len(visit_match) > 0 and models:
        feature_row = visit_match.iloc[0].to_dict()
        with st.expander("🔍 Why these probabilities?", expanded=True):
            st.caption(
                "Each row shows how many percentage points one factor moves this artist's probability compared "
                "with a typical touring visit (the median of each number and the most common region and season "
                "in past touring visits). Think of this table as the reasoning behind the percentages you see "
                "for this artist above. Green pushes toward YES, red toward NO. The factors cover the artist's "
                "Michigan history (earlier visits, time since the last one, past return rate, regions and venues "
                "played before) and this visit itself (number of shows, songs per show, region, season)."
            )
            st.caption(
                "*These are patterns the model learned from past setlist.fm data, not causes, and each factor is "
                "measured on its own, so the points don't add up to the probability. Genre is used by the model "
                "but not listed, because about 4 in 10 artists have no genre on MusicBrainz.*"
            )
            why_cols = st.columns(2)
            for col, (target, title) in zip(why_cols, [("returned_12mo", "Return in 12 months"),
                                                        ("new_region", "New region (if returning)")]):
                if target not in models:
                    continue
                feats = infos.get(target, {}).get("features", DEFAULT_FEATURES)
                base, effects = explain_prediction(models[target], feature_row, feats, typical)
                with col:
                    st.markdown(f"**{title}: {fmt_pct(base)}**")
                    top = pd.DataFrame(effects[:6])
                    st.dataframe(
                        top.style.map(lambda v: "color: #1a7f37" if v > 0 else ("color: #cf222e" if v < 0 else ""),
                                      subset=["Effect (pts)"]).format({"Effect (pts)": "{:+.1f}"}),
                        hide_index=True, use_container_width=True,
                    )
else:
    hist_rate = artist_visits["returned_12mo"].dropna().mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Live Prediction", "Outside 12m Window")
    c2.metric("Historical Return Rate", fmt_pct(hist_rate))
    c3.metric("Last Visit", str(latest["start"]), delta=f"{latest['cities']} ({latest['main_region']})",
              delta_color="off", delta_arrow="off")

# Visual split: History Table + Michigan Map
left_col, right_col = st.columns([1.6, 1.0], gap="medium")

with left_col:
    st.markdown("##### Michigan Visit History")
    cols = [c for c in ["start", "cities", "main_region", "shows_in_visit", "returned_12mo", "new_region"] if c in artist_visits.columns]
    hist_table = artist_visits[cols].copy()
    if "returned_12mo" in hist_table.columns:
        hist_table["returned_12mo"] = hist_table["returned_12mo"].map({1.0: "YES", 0.0: "NO"}).fillna("⏳ Live")
    if "new_region" in hist_table.columns:
        hist_table["new_region"] = hist_table["new_region"].map({1.0: "YES", 0.0: "Same"}).fillna("—")

    st.dataframe(
        hist_table,
        use_container_width=True,
        hide_index=True,
        height=240,
        column_config={
            "start": "Date",
            "cities": "Cities",
            "main_region": "Region",
            "shows_in_visit": st.column_config.NumberColumn("Shows", format="%d"),
            "returned_12mo": "Returned?",
            "new_region": "New Region?",
        },
    )

with right_col:
    st.markdown("##### Michigan Show Map")
    if shows_df is not None and {"artist_key", "lat", "lon"}.issubset(shows_df.columns):
        artist_shows = shows_df[shows_df["artist_key"] == artist_key].dropna(subset=["lat", "lon"])
        if len(artist_shows) > 0:
            st.map(artist_shows[["lat", "lon"]], zoom=5, height=240)
        else:
            st.caption("No coordinates available.")
    else:
        st.caption("Map unavailable.")

# ---------------------------------------------------------------------------
# 3. Tabs: one per user view, plus model and monitoring
# ---------------------------------------------------------------------------
st.divider()
tab_touring, tab_local, tab_model, tab_sim = st.tabs([
    "📡 Touring Comebacks (venues & promoters)",
    "🏠 Local Talent Radar (radio)",
    "📊 Model & Monitoring",
    "🎛️ What-If Simulator",
])

with tab_touring:
    st.markdown(
        "**Touring acts that played Michigan in the last 12 months and haven't been back yet, ranked by "
        "Return Prob.** Each row is the artist's most recent Michigan visit: when it started, the cities and "
        "main region it covered, and the artist's genre (from MusicBrainz).\n\n"
        "- **Return Prob**: the model's predicted probability that the artist plays Michigan again within "
        "12 months of that visit.\n"
        "- **New Region Prob**: the model's predicted probability that, *if they come back*, their next visit "
        "is mainly in a different region than this one.\n\n"
        "Example: 95% Return Prob and 92% New Region Prob means the artist is very likely to return, and "
        "probably somewhere other than the region listed. Use the filters to narrow to one region or genre; "
        "the top 50 are shown."
    )
    st.caption("*The percentages are best used to rank artists against each other rather than as exact odds. "
               "Artists drop off this list once they return, since their answer is then known.*")
    f1, f2 = st.columns(2)
    with f1:
        region_choice = st.selectbox("Region of last visit", ["All Regions"] + sorted(live_df["main_region"].dropna().unique().tolist()))
    with f2:
        genre_choice = st.selectbox("Genre", ["All Genres"] + sorted(live_df["top_genre"].dropna().unique().tolist()))

    radar = live_df[live_df["is_local"] == 0].copy()
    if region_choice != "All Regions":
        radar = radar[radar["main_region"] == region_choice]
    if genre_choice != "All Genres":
        radar = radar[radar["top_genre"] == genre_choice]
    if "prob_returned_12mo" in radar.columns:
        radar = radar.sort_values("prob_returned_12mo", ascending=False)

    radar_cols = [c for c in ["artist_name", "start", "cities", "main_region", "top_genre", "prob_returned_12mo", "prob_new_region"] if c in radar.columns]
    radar_display = radar[radar_cols].head(50).copy()
    for pcol in ["prob_returned_12mo", "prob_new_region"]:
        if pcol in radar_display.columns:
            radar_display[pcol] = (radar_display[pcol] * 100.0).round(1)

    st.dataframe(
        radar_display,
        use_container_width=True,
        hide_index=True,
        height=360,
        column_config={
            "artist_name": "Artist",
            "start": "Last Visit",
            "cities": "Cities",
            "main_region": "Region",
            "top_genre": "Genre",
            "prob_returned_12mo": st.column_config.ProgressColumn("Return Prob", min_value=0, max_value=100, format="%.0f%%"),
            "prob_new_region": st.column_config.ProgressColumn("New Region Prob", min_value=0, max_value=100, format="%.0f%%"),
        },
    )

with tab_local:
    st.markdown("Michigan-based artists ranked by Michigan shows in the last 12 months. "
                "Growth and new regions are signs an act is getting noticed.")
    if local_df is None or len(local_df) == 0:
        st.caption("No `data/local_artists.csv` yet. Run `python run_pipeline.py`.")
    else:
        l1, _ = st.columns(2)
        with l1:
            local_region = st.selectbox("Played in region (last 12 months)", ["All Regions"] + REGIONS)
        local_view = local_df.copy()
        if local_region != "All Regions":
            local_view = local_view[local_view["regions_last_12mo"].fillna("").str.contains(local_region, regex=False)]
        st.dataframe(
            local_view[["artist_name", "shows_last_12mo", "change_vs_prev_year", "regions_last_12mo",
                        "last_show", "last_venue", "last_city", "total_mi_shows"]].head(100),
            use_container_width=True,
            hide_index=True,
            height=360,
            column_config={
                "artist_name": "Artist",
                "shows_last_12mo": st.column_config.NumberColumn("Shows (12 mo)", format="%d"),
                "change_vs_prev_year": st.column_config.NumberColumn("Change vs prev year", format="%+d"),
                "regions_last_12mo": "Regions (12 mo)",
                "last_show": "Last Show",
                "last_venue": "Venue",
                "last_city": "City",
                "total_mi_shows": st.column_config.NumberColumn("All-time MI Shows", format="%d"),
            },
        )

with tab_model:
    st.markdown("##### Model health checks")
    if alerts_df is None:
        st.caption("No `data/alerts.csv` yet. Run `python run_pipeline.py`.")
    elif len(alerts_df) == 0:
        st.success("All checks passing.", icon="✅")
    else:
        for _, a in alerts_df.iterrows():
            (st.error if a["level"] == "error" else st.warning)(f"**{a['target']}**: {a['message']}")
    st.caption("Checked on every pipeline run. A model is flagged if its ROC-AUC falls below the minimum, "
               "if a retrain was not deployed, or if the real YES rate drifts from what the model was tested on. "
               "Thresholds are set in config.py.")

    rows = []
    for key, label in [("returned_12mo", "Return (12m)"), ("new_region", "New Region")]:
        info = infos.get(key)
        if info:
            tm = info.get("test_metrics", {})
            bm = info.get("baseline_test_metrics", {})
            rows.append({
                "Target": label,
                "Model": info.get("model", "N/A"),
                "Trained": info.get("trained_on", ""),
                "ROC-AUC": tm.get("roc_auc"),
                "Baseline ROC-AUC": bm.get("roc_auc"),
                "Precision (YES)": tm.get("precision_yes"),
                "Recall (YES)": tm.get("recall_yes"),
                "Test rows": tm.get("n"),
            })
    if rows:
        st.markdown("##### Current models (test set: 2023 onward)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Baseline rules: 'visited Michigan before' (return) and 'already played 2+ regions' (new region).")
    else:
        st.caption("No model info found. Run `python run_pipeline.py`.")

    st.markdown("##### Past predictions checked against what happened")
    st.markdown(
        "Every pipeline run saves the predictions it made that day. A prediction can only be judged once its "
        "answer is known, so a day's predictions are checked once a full year has passed since that day. By then "
        "every artist in that batch has either come back or not.\n\n"
        "**Example:** on Dec 7, 2026 the model gave Artist X a 70% chance of returning within 12 months. On the "
        "first pipeline run after Dec 7, 2027, it looks up whether X actually played Michigan again in that window."
    )
    if monitor_df is None or len(monitor_df) == 0:
        st.caption("No predictions are old enough to check yet.")
    else:
        st.dataframe(
            monitor_df, use_container_width=True, hide_index=True,
            column_config={
                "predicted_on": "Predicted On", "target": "Target", "n_resolved": "Resolved",
                "roc_auc": "ROC-AUC", "accuracy": "Accuracy", "avg_predicted": "Avg Predicted",
                "actual_yes_rate": "Actual YES Rate",
            },
        )
        st.caption("ROC-AUC on resolved predictions should stay close to the test ROC-AUC above. "
                   "Avg Predicted runs higher than the real rate by design (the models weight YES and NO "
                   "equally), so watch for changes in Actual YES Rate rather than the gap.")

with tab_sim:
    if "returned_12mo" not in models or "new_region" not in models:
        st.caption("Model `.joblib` files not found in `models/`.")
    else:
        st.markdown("Describe a made-up Michigan visit and see what both models predict for it. Each input is "
                    "one of the features the models use; hover the ⓘ next to a label for what it means. "
                    "With **Prior Visits** set to 0 (a first visit), the history inputs are ignored.")
        with st.form("quick_sim"):
            s1, s2, s3 = st.columns(3)
            with s1:
                prior_visits = st.number_input(
                    "Prior Visits", 0, 50, 2,
                    help="How many earlier Michigan visits the artist had before this one. 0 = first time in Michigan.")
                months_prev = st.number_input(
                    "Months Since Last", 1.0, 120.0, 12.0, step=1.0,
                    help="Months between the end of the artist's previous Michigan visit and the start of this one.")
                past_rate = st.slider(
                    "Past Return Rate", 0.0, 1.0, 0.5, step=0.1,
                    help="Share of the artist's earlier Michigan visits after which they came back within 12 months. "
                         "0.5 = they came back after half of them.")
                regions_before = st.number_input(
                    "Prior Regions", 0, 6, 1,
                    help="How many different Michigan regions the artist played on earlier visits.")
            with s2:
                main_region = st.selectbox(
                    "Region", REGIONS, help="The region where most of this visit's shows are.")
                season = st.selectbox(
                    "Season", SEASONS, index=2, help="Season of the visit's first show.")
                top_genre = st.selectbox(
                    "Genre", GENRES,
                    help="The artist's genre, from MusicBrainz tags. Use other/unknown if the genre isn't known.")
                shows_in_visit = st.number_input(
                    "Shows in Visit", 1, 10, 1,
                    help="Michigan shows on this trip. Shows 6 days or less apart count as one visit.")
            with s3:
                set_length = st.number_input(
                    "Songs / Show", 5, 45, 18, help="Typical number of songs played per show on this visit.")
                played_venue = st.checkbox(
                    "Played Venue Before", value=False,
                    help="Tick if the artist played at least one of this visit's venues on an earlier Michigan visit.")

            run_sim = st.form_submit_button("Predict", type="primary", use_container_width=True)

        if run_sim:
            first = prior_visits == 0
            row_data = {
                "prior_mi_visits": int(prior_visits),
                "months_since_prev_visit": np.nan if first else float(months_prev),
                "past_return_rate": np.nan if first else float(past_rate),
                "regions_played_before": 0 if first else int(min(regions_before, prior_visits)),
                "shows_in_visit": int(shows_in_visit),
                "set_length": float(set_length),
                "played_venue_before": int(played_venue),
                "main_region": str(main_region),
                "season": str(season),
                "top_genre": str(top_genre),
            }
            ret_feats = infos.get("returned_12mo", {}).get("features", DEFAULT_FEATURES)
            reg_feats = infos.get("new_region", {}).get("features", DEFAULT_FEATURES)
            X_ret = pd.DataFrame([{k: row_data.get(k, np.nan) for k in ret_feats}])
            X_reg = pd.DataFrame([{k: row_data.get(k, np.nan) for k in reg_feats}])
            for col in CATEGORICAL_COLS:
                if col in X_ret.columns:
                    X_ret[col] = X_ret[col].astype(str)
                if col in X_reg.columns:
                    X_reg[col] = X_reg[col].astype(str)

            pr = float(models["returned_12mo"].predict_proba(X_ret)[0, 1])
            pg = float(models["new_region"].predict_proba(X_reg)[0, 1])
            o1, o2 = st.columns(2)
            o1.metric("Return in 12 Months", fmt_pct(pr))
            o2.metric("New Region", fmt_pct(pg))
