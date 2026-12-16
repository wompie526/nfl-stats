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
    st.info("No events with odds returned right now.")
    st.stop()

labels = []
for ev in events:
    labels.append(team_name(ev, "away") + " @ " + team_name(ev, "home"))
pick = st.selectbox("Game", range(len(events)), format_func=lambda i: labels[i])
ev = events[pick]

status = ev.get("status") or {}
if status.get("live"):
    state = "LIVE"
elif status.get("completed") or status.get("finalized"):
    state = "Final"
else:
    state = "Not started"
home = (ev.get("teams", {}).get("home") or {}).get("score")
away = (ev.get("teams", {}).get("away") or {}).get("score")
msg = "Status: " + state
if home is not None and away is not None:
    msg = msg + " | Score: " + str(away) + " - " + str(home)
st.caption(msg)

players = ev.get("players", {})
game_results = (ev.get("results") or {}).get("game") or {}
all_odds = ev.get("odds", {})

rows = []
for oid, o in all_odds.items():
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

    under = all_odds.get(oid.replace("-over", "-under")) or {}
    over_books = o.get("byBookmaker") or {}
    under_books = under.get("byBookmaker") or {}

    book_lines = {}
    for book, b in over_books.items():
        book_lines[book] = to_num(b.get("overUnder"))
    valid = [v for v in book_lines.values() if v is not None]
    cons_line = None
    if valid:
        cons_line = max(set(valid), key=valid.count)
        line = cons_line

    probs = []
    best = None
    best_p = None
    books = {}
    for book, b in over_books.items():
        books[book] = b.get("overUnder")
        if book_lines.get(book) != cons_line:
            continue
        po = to_prob(b.get("odds"))
        if po is None:
            continue
        if best_p is None or po < best_p:
            best_p = po
            best = book + " " + str(b.get("odds"))
        pu = to_prob((under_books.get(book) or {}).get("odds"))
        if pu is not None:
            probs.append(po / (po + pu))

    mkt = None
    spread = None
    if probs:
        mkt = round(100.0 * sum(probs) / len(probs))
        if len(probs) > 1:
            spread = round(100.0 * (max(probs) - min(probs)))

    fp = to_prob(o.get("fairOdds"))
    fair = None
    if fp is not None:
        fair = round(100.0 * fp)

    live = (game_results.get(ent) or {}).get(o.get("statID"))
    rows.append({
        "Player": pname,
        "Stat": o.get("statID"),
        "Line": line,
        "pkey": norm(pname),
        "Live": live,
        "Mkt over %": mkt,
        "Fair over %": fair,
        "Book spread": spread,
        "Best over": best,
        "books": books,
    })

if not rows:
    st.warning("No player props found for this game yet.")
    st.stop()

alldf = pd.DataFrame(rows)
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

df = alldf[alldf["Stat"] == stat_sel].copy().reset_index(drop=True)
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
    rec = {
        "Player": r["Player"],
        "Opp": opp,
        "Line": r["Line"],
        "Live": r["Live"],
        "Mkt over %": r["Mkt over %"],
        "Fair over %": r["Fair over %"],
        "Book spread": r["Book spread"],
        "Best over": r["Best over"],
    }
    line = to_num(r["Line"])
    live_val = to_num(r["Live"])

    if live_val is not None and line is not None and line > 0:
        rec["Live % of line"] = round(100.0 * live_val / line)

    if col and line is not None:
        g = stats[stats["pkey"] == key]
        g = g.sort_values(["season", "week"])
        l10 = g.tail(10)
        if len(l10) > 0:
            rec["Avg L5"] = round(g.tail(5)[col].mean(), 1)
            rec["Avg L10"] = round(l10[col].mean(), 1)
            rec["Over % L10"] = pct((l10[col] > line).sum(), len(l10))
        cur = g[g["season"] == latest]
        if len(cur) > 0:
            rec["Over % season"] = pct((cur[col] > line).sum(), len(cur))
        if opp:
            vs = g[g["opponent_team"] == opp]
            if len(vs) > 0:
                rec["Games vs Opp"] = len(vs)
                rec["Avg vs Opp"] = round(vs[col].mean(), 1)
                rec["Over % vs Opp"] = pct((vs[col] > line).sum(), len(vs))
        pos = cur_pos.get(key)
        if opp and pos in ranks and opp in ranks[pos][0].index:
            al, rk = ranks[pos]
            rec["Def rank vs pos"] = (
                str(int(rk[opp])) + " of " + str(len(rk))
                + " (" + str(round(al[opp], 1)) + "/g)"
            )
    out.append(rec)

order = [
    "Player", "Opp", "Line", "Live", "Live % of line",
    "Mkt over %", "Fair over %", "Book spread", "Best over",
    "Over % L10", "Over % vs Opp", "Over % season", "Avg L5", "Avg L10",
    "Games vs Opp", "Avg vs Opp", "Def rank vs pos",
]
res = pd.DataFrame(out).reindex(columns=order)
books = pd.DataFrame(list(df["books"]))
final = pd.concat([res, books], axis=1)

pct_cols = [
    "Live % of line", "Mkt over %", "Fair over %", "Over % L10",
    "Over % vs Opp", "Over % season",
]
cfg = {}
for c in pct_cols:
    cfg[c] = st.column_config.NumberColumn(c, format="%.0f%%")
cfg["Book spread"] = st.column_config.NumberColumn(
    "Book spread", format="%.0f pts"
)

st.dataframe(
    final,
    use_container_width=True,
    hide_index=True,
    column_config=cfg,
)
if not col:
    st.caption("No history mapping for this stat yet.")
else:
    st.caption(
        "Mkt over % = books' chance of the over at the most common line, "
        "vig removed. Fair over % = the data provider's own fair-odds "
        "estimate. Book spread = gap between the most and least bullish "
        "book. Best over = best price at that line. Over % = share of "
        "games over the line. Def rank vs pos: 1 = allows the most."
    )

with st.expander("Show raw data (for debugging)"):
    sample = dict(list(all_odds.items())[:3])
    res_sample = dict(list(game_results.items())[:3])
    st.json({
        "status": ev.get("status"),
        "teams": ev.get("teams"),
        "results_sample": res_sample,
        "sample_odds": sample,
    })