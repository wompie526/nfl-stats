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

# props stat name -> nflverse column
STAT_MAP = {
    "passing_yards": "passing_yards",
    "passing_touchdowns": "passing_tds",
    "rushing_yards": "rushing_yards",
    "receiving_yards": "receiving_yards",
    "receiving_receptions": "receptions",
    "receptions": "receptions",
}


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
    df = nfl.load_player_stats([2025, 2024]).to_pandas()
    df = df[df["season_type"] == "REG"]
    if "player_display_name" in df.columns:
        df["pname"] = df["player_display_name"].str.lower()
    else:
        df["pname"] = df["player_name"].str.lower()
    return df


def team_name(ev, side):
    t = ev.get("teams", {}).get(side, {})
    n = t.get("names", {})
    return n.get("long") or n.get("short") or side


try:
    events = get_events(KEY)
except Exception as e:
    st.error("Could not load odds: " + str(e))
    st.stop()

if not events:
    st.info("No events with odds returned right now.")
    st.stop()

labels = []
for ev in events:
    labels.append(team_name(ev, "away") + " @ " + team_name(ev, "home"))
pick = st.selectbox("Game", range(len(events)), format_func=lambda i: labels[i])
ev = events[pick]

players = ev.get("players", {})
rows = []
for oid, o in ev.get("odds", {}).items():
    if o.get("betTypeID") != "ou" or o.get("sideID") != "over":
        continue
    if o.get("periodID") != "game":
        continue
    ent = o.get("statEntityID")
    if ent in ("all", "home", "away", None):
        continue
    pid = o.get("playerID") or ent
    pname = players.get(pid, {}).get("name") or str(pid)
    line = o.get("bookOverUnder") or o.get("fairOverUnder")
    row = {
        "Player": pname,
        "Stat": o.get("statID"),
        "Line": line,
    }
    for book, b in (o.get("byBookmaker") or {}).items():
        row[book] = b.get("overUnder")
    rows.append(row)

if not rows:
    st.warning("No player props found for this game yet.")
else:
    df = pd.DataFrame(rows)
    stat_sel = st.selectbox("Stat", sorted(df["Stat"].dropna().unique()))
    df = df[df["Stat"] == stat_sel].copy()
    stats = get_stats()
    col = STAT_MAP.get(stat_sel)

    avg5, avg10, hit = [], [], []
    for _, r in df.iterrows():
        a5 = a10 = h = None
        try:
            line = float(r["Line"])
        except Exception:
            line = None
        if col and col in stats.columns and line is not None:
            g = stats[stats["pname"] == str(r["Player"]).lower()]
            g = g.sort_values(["season", "week"])
            last10 = g.tail(10)
            if len(last10) > 0:
                a10 = round(last10[col].mean(), 1)
                a5 = round(g.tail(5)[col].mean(), 1)
                h = str(int((last10[col] > line).sum()))
                h = h + "/" + str(len(last10))
        avg5.append(a5)
        avg10.append(a10)
        hit.append(h)

    df["Avg L5"] = avg5
    df["Avg L10"] = avg10
    df["Over hits L10"] = hit
    st.dataframe(df, use_container_width=True, hide_index=True)
    if not col:
        st.caption("No history mapping for this stat yet.")

with st.expander("Show raw data (for debugging)"):
    sample = dict(list(ev.get("odds", {}).items())[:3])
    st.json({"teams": ev.get("teams"), "sample_odds": sample})
