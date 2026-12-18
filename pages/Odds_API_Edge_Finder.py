import math
from datetime import date

import nflreadpy as nfl
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Edge Finder (Odds API)", layout="wide")
st.title("Edge Finder - Odds API")

KEY = st.secrets.get("ODDS_API_KEY", "")
if not KEY:
    st.error("Add ODDS_API_KEY under Settings > Secrets, then reboot.")
    st.stop()

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"

MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_pass_tds": "passing_tds",
}
DEFAULT_MARKETS = [
    "player_pass_yds", "player_rush_yds",
    "player_reception_yds", "player_receptions",
]
COUNT_COLS = ["receptions", "passing_tds", "rushing_tds", "receiving_tds"]
SCRIPT_PASS = ["passing_yards", "receiving_yards", "receptions"]

# Realistic volatility floors so small samples don't create 80%+ certainties
MIN_STD_DEV = {
    "passing_yards": 48.0,
    "rushing_yards": 20.0,
    "receiving_yards": 22.0,
    "receptions": 1.6,
    "passing_tds": 0.85,
}

# Minimum starter/rotation volume to filter out boom/bust backups
MIN_VOLUME = {
    "passing_yards": 150.0,
    "rushing_yards": 25.0,
    "receiving_yards": 25.0,
    "receptions": 2.5,
    "passing_tds": 0.8,
}

TEAM_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
    "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE",
    "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def norm(name):
    n = str(name).lower()
    for ch in [".", "'", "-", "\u2019"]:
        n = n.replace(ch, "")
    skip = ["jr", "sr", "ii", "iii", "iv"]
    parts = [p for p in n.split() if p not in skip]
    return " ".join(parts)


def to_num(x):
    try:
        v = float(x)
    except Exception:
        return None
    if v != v:
        return None
    return v


def implied(odds):
    o = to_num(odds)
    if o is None or o == 0:
        return None
    if o < 0:
        return -o / (-o + 100.0)
    return 100.0 / (o + 100.0)


def to_decimal(odds):
    o = to_num(odds)
    if o is None or o == 0:
        return None
    if o > 0:
        return o / 100.0 + 1.0
    return 100.0 / abs(o) + 1.0


def norm_cdf(x, mu, sd):
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def poisson_cdf(k, mu):
    total = 0.0
    term = math.exp(-mu)
    for i in range(int(k) + 1):
        if i > 0:
            term = term * mu / i
        total += term
    return min(total, 1.0)


def kelly_stake(prob, price, bankroll, fraction, cap_pct):
    dec = to_decimal(price)
    if dec is None:
        return 0.0, 0.0
    b = dec - 1.0
    full = (b * prob - (1.0 - prob)) / b
    if full <= 0:
        return 0.0, 0.0
    pct = min(full * fraction * 100.0, cap_pct)
    return bankroll * pct / 100.0, pct


def script_mult(col, spread, total):
    implied_total = total / 2.0 - spread / 2.0
    factor = implied_total / 22.5
    adj = 1.0 + (factor - 1.0) * 0.30
    if spread >= 6.5 and col in SCRIPT_PASS:
        adj = adj * 1.03
    elif spread <= -6.5 and col == "rushing_yards":
        adj = adj * 1.03
    return adj


@st.cache_data(ttl=600)
def get_events(key):
    r = requests.get(BASE + "/events", params={"apiKey": key}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError("HTTP " + str(r.status_code) + " " + r.text[:120])
    return r.json()


def fetch_event_odds(key, event_id, markets):
    r = requests.get(
        BASE + "/events/" + event_id + "/odds",
        params={
            "apiKey": key,
            "regions": "us",
            "markets": markets,
            "oddsFormat": "american",
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError("HTTP " + str(r.status_code) + " " + r.text[:120])
    info = {
        "remaining": r.headers.get("x-requests-remaining"),
        "last": r.headers.get("x-requests-last"),
    }
    return r.json(), info


@st.cache_data(ttl=1800)
def get_stats():
    today = date.today()
    cur = today.year if today.month >= 9 else today.year - 1
    frames = []
    for s in [cur, cur - 1]:
        try:
            frames.append(nfl.load_player_stats([s]).to_pandas())
        except Exception:
            pass
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[df["season_type"] == "REG"]
    df = df[df["opponent_team"].notna()].copy()
    if "player_display_name" in df.columns:
        names = df["player_display_name"]
    else:
        names = df["player_name"]
    df["pkey"] = names.map(norm)
    return df.sort_values(["season", "week"])


def game_context(data, home_name):
    totals = []
    home_spreads = []
    for bm in data.get("bookmakers", []):
        for mkt in bm.get("markets", []):
            for out in mkt.get("outcomes", []):
                pt = to_num(out.get("point"))
                if pt is None:
                    continue
                if mkt.get("key") == "totals" and out.get("name") == "Over":
                    totals.append(pt)
                if mkt.get("key") == "spreads" and out.get("name") == home_name:
                    home_spreads.append(pt)
    total = float(pd.Series(totals).median()) if totals else None
    hs = float(pd.Series(home_spreads).median()) if home_spreads else None
    return total, hs


stats = get_stats()
if stats is None:
    st.error("Could not load player stats right now. Try again soon.")
    st.stop()

latest = int(stats["season"].max())
cur_team = stats.groupby("pkey")["team"].last()
hist = {k: g for k, g in stats.groupby("pkey")}
cur_stats = stats[stats["season"] == latest]

def_mult = {}
for col in sorted(set(MARKETS.values())):
    if col not in cur_stats.columns:
        continue
    wk = cur_stats.groupby(["opponent_team", "week"])[col].sum()
    per = wk.groupby("opponent_team").mean()
    league = per.mean()
    if league and league > 0:
        for opp, v in per.items():
            def_mult[(opp, col)] = 1.0 + (v / league - 1.0) * 0.40

with st.expander("Settings", expanded=False):
    a, b = st.columns(2)
    bankroll = a.number_input(
        "Bankroll ($)", min_value=0.0, value=100.0, step=50.0
    )
    kfrac = b.number_input(
        "Kelly fraction", min_value=0.05, max_value=1.0,
        value=0.25, step=0.05
    )
    c, d = st.columns(2)
    min_edge = c.number_input(
        "Minimum edge (%)", min_value=0.0, value=3.0, step=0.5
    )
    max_edge = d.number_input(
        "Max edge sanity cap (%)", min_value=5.0, value=15.0, step=1.0
    )
    e, f = st.columns(2)
    cap_pct = e.number_input(
        "Max bet (% of bankroll)", min_value=0.1, value=3.0, step=0.5
    )
    last_n = int(f.number_input(
        "Recent games used", min_value=3, max_value=17, value=8, step=1
    ))
    g, h = st.columns(2)
    min_games = int(g.number_input(
        "Minimum games of data", min_value=3, max_value=17, value=6, step=1
    ))
    filter_backups = h.checkbox(
        "Filter out low-volume backups", value=True
    )

try:
    events = get_events(KEY)
except Exception as err:
    st.error("Could not load games: " + str(err))
    st.stop()

if not events:
    st.info("No upcoming games found.")
    st.stop()

ev_labels = [
    ev["away_team"] + " @ " + ev["home_team"]
    + " (" + str(ev.get("commence_time", ""))[:10] + ")"
    for ev in events
]

picked = st.multiselect(
    "Games to scan (each game costs credits)",
    range(len(events)),
    default=[0],
    format_func=lambda i: ev_labels[i],
)
mk_sel = st.multiselect(
    "Prop markets", list(MARKETS.keys()), default=DEFAULT_MARKETS
)
cost_each = len(mk_sel) + 2
st.caption(
    "Estimated cost: " + str(len(picked)) + " game(s) x " + str(cost_each)
    + " credits (" + str(len(mk_sel)) + " prop markets + spreads + totals) = "
    + str(len(picked) * cost_each) + " credits. The free plan has 500 a month."
)

if "odds_data" not in st.session_state:
    st.session_state["odds_data"] = {}
store = st.session_state["odds_data"]

b1, b2 = st.columns(2)
if b1.button("Fetch odds (uses credits)"):
    if not picked or not mk_sel:
        st.warning("Pick at least one game and one market.")
    else:
        mk_str = ",".join(["spreads", "totals"] + mk_sel)
        for i in picked:
            ev = events[i]
            try:
                data, info = fetch_event_odds(KEY, ev["id"], mk_str)
                store[ev["id"]] = (data, info, ev)
            except Exception as err:
                st.error("Fetch failed for " + ev_labels[i] + ": " + str(err))
if b2.button("Clear fetched data"):
    st.session_state["odds_data"] = {}
    st.rerun()


def build_model(pkey, col, h_abbr, a_abbr, total, hs):
    g = hist.get(pkey)
    if g is None or col not in g.columns:
        return None
    team = cur_team.get(pkey)
    if team == h_abbr:
        opp = a_abbr
        sp = hs
    elif team == a_abbr:
        opp = h_abbr
        sp = None if hs is None else -hs
    else:
        return None

    all_vals = g[col].dropna()
    recent_vals = all_vals.tail(last_n)
    if len(recent_vals) < min_games:
        return None

    # Blend 60% recent form + 40% broader sample to reduce noise
