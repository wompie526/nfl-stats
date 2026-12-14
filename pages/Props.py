import re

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
    n = re.sub(r"[.'’]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", n)
    return re.sub(r"\s+", " ", n).strip()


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
    st.stop()

alldf = pd.DataFrame(rows)
alldf["pkey"] = alldf["Player"].map(norm)
stats = get_stats()

recent = stats.sort_values(["season", "week"])
cur_team = recent.groupby("pkey")["team"].last()
cur_pos = recent.groupby("pkey")["position"].last()

counts = alldf["pkey"].map(cur_team).dropna().value_counts()
two = list(counts.index[:2])


def opp_of(key):
    team = cur_team.get(key)
    if len(two) == 2 and team in two:
        return two[1] if team == two[0] else two[0]
    return None


all_stats = list(alldf["Stat"].dropna().unique())
mapped = sorted([s for s in all_stats if s in STAT_MAP])
other = sorted([s for s in all_stats if s not in STAT_MAP])
stat_sel = st.selectbox("Stat", mapped + other)

df = alldf[alldf["Stat"] == stat_sel].copy()
col = STAT_MAP.get(stat_sel)
if col and col not in stats.columns:
    col = None

latest = stats["season"].max()
ranks = {}
if col:
    d = stats[stats["season"] == latest]
    for pos in ["QB", "RB", "WR", "TE"]:
        dp = d[d["position"] == pos]
        per_game = dp.groupby(["week", "opponent_team"])[col].sum()
        al = per_game.groupby("opponent_team").mean()
        rk = al.rank(ascending=False, method="min")
        ranks[pos] = (al, rk)

out = []
for _, r in df.iterrows():
    key = r["pkey"]
    opp = opp_of(key)
    rec = {"Player": r["Player"], "Opp": opp, "Line": r["Line"]}
    try:
        line = float(r["Line"])
    except Exception:
        line = None
    if col and line is not None:
        g = stats[stats["pkey"] == key]
        g = g.sort_values(["season", "week"])
        l10 = g.tail(10)
        if len(l10) > 0:
            rec["Avg L5"] = round(g.tail(5)[col].mean(), 1)
            rec["Avg L10"] = round(l10[col].mean(), 1)
            n = int((l10[col] > line).sum())
            rec["Over L10"] = str(n) + "/" + str(len(l10))
        if opp:
            vs = g[g["opponent_team"] == opp]
            if len(vs) > 0:
                rec["Games vs Opp"] = len(vs)
                rec["Avg vs Opp"] = round(vs[col].mean(), 1)
                n = int((vs[col] > line).sum())
                rec["Over vs Opp"] = str(n) + "/" + str(len(vs))
        pos = cur_pos.get(key)
        if opp and pos in ranks and opp in ranks[pos][0].index:
            al, rk = ranks[pos]
            rec["Def rank vs pos"] = (
                str(int(rk[opp])) + " of " + str(len(rk))
                + " (" + str(round(al[opp], 1)) + "/g)"
            )
    out.append(rec)

order = [
    "Player", "Opp", "Line", "Avg L5", "Avg L10", "Over L10",
    "Games vs Opp", "Avg vs Opp", "Over vs Opp", "Def rank vs pos",
]
res = pd.DataFrame(out).reindex(columns=order).reset_index(drop=True)
drop_cols = ["Player", "Stat", "Line", "pkey"]
books = df.drop(columns=drop_cols).reset_index(drop=True)
final = pd.concat([res, books], axis=1)

st.dataframe(final, use_container_width=True, hide_index=True)
if not col:
    st.caption("No history mapping for this stat yet.")
else:
    st.caption(
        "Over L10 = games over the line in his last 10. "
        "Def rank vs pos: 1 = allows the most of this stat per game "
        "to that position in " + str(latest) + " (softest)."
    )

with st.expander("Show raw data (for debugging)"):
    sample = dict(list(ev.get("odds", {}).items())[:3])
    st.json({"teams": ev.get("teams"), "sample_odds": sample})
