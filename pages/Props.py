import nflreadpy as nfl
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="NFL Props", layout="wide")
st.title("NFL Player Props")

KEY = st.secrets.get("SGO_KEY", "")
if not KEY:
    st.error("Add SGO_KEY under Settings > Secrets, then reboot.")
    st.stop()

API = "https://api.sportsgameodds.com/v2/events"
SEASONS = [2025, 2024, 2023]

STAT_MAP = {
    "passing_yards": "passing_yards",
    "passing_touchdowns": "passing_tds",
    "passing_completions": "completions",
    "passing_attempts": "attempts",
    "passing_interceptions": "passing_interceptions",
    "rushing_yards": "rushing_yards",
    "rushing_touchdowns": "rushing_tds",
    "rushing_attempts": "carries",
    "receiving_yards": "receiving_yards",
    "receiving_receptions": "receptions",
    "receiving_touchdowns": "receiving_tds",
    "receptions": "receptions",
}


def norm(name):
    n = str(name).lower()
    for ch in [".", "'", "-", "\u2019"]:
        n = n.replace(ch, "")
    skip = ["jr", "sr", "ii", "iii", "iv"]
    parts = [p for p in n.split() if p not in skip]
    return " ".join(parts)


def pct(n, d):
    if not d:
        return None
    return round(100.0 * n / d)


def to_num(x):
    try:
        v = float(x)
    except Exception:
        return None
    if v != v:
        return None
    return v


def to_prob(odds):
    o = to_num(str(odds).replace("+", ""))
    if o is None or o == 0:
        return None
    if o < 0:
        return -o / (-o + 100.0)
    return 100.0 / (o + 100.0)


@st.cache_data(ttl=600)
def get_events(key):
    r = requests.get(
        API,
        params={
            "apiKey": key,
            "leagueID": "NFL",
            "oddsAvailable": "true",
            "limit": 20,
        },
        headers={"X-Api-Key": key},
        timeout=30,
    )
    r.raise_for_status()
    return r.json().get("data", [])


@st.cache_data
def get_stats():
    df = nfl.load_player_stats(SEASONS).to_pandas()
    df = df[df["season_type"] == "REG"]
    df = df[df["opponent_team"].notna()].copy()
    if "player_display_name" in df.columns:
        names = df["player_display_name"]
    else:
        names = df["player_name"]
    df["pkey"] = names.map(norm)
    return df


def team_name(ev, side):
    t = ev.get("teams", {}).get(side, {})
    n = t.get("names", {})
    return n.get("long") or n.get("short") or side


if st.button("Refresh odds and live stats"):
    get_events.clear()
    st.rerun()

try:
    events = get_events(KEY)
except Exception as e:
    st.error("Could not load odds: " + str(e))
    st.stop()

if not events:
    st.info("No events with