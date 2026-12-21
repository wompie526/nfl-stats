import math
import os
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import nflreadpy as nfl
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Edge Finder (Odds API)", layout="wide")
st.title("Edge Finder - +EV Props and CLV")

KEY = st.secrets.get("ODDS_API_KEY", "")
if not KEY:
    st.error("Add ODDS_API_KEY under Settings > Secrets, then reboot.")
    st.stop()

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
LOG_PATH = "nfl_ev_log.csv"
SHARP_BOOK = "pinnacle"
POSITIONS = ["QB", "RB", "WR", "TE"]

MARKET_COL = {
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
COUNT_COLS = ["receptions", "passing_tds"]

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

TEAM_ABBR_MAP = {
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

BOOK_DISPLAY_MAP = {
    "draftkings": "DraftKings",
    "fanduel": "FanDuel",
    "betmgm": "BetMGM",
    "caesars": "Caesars",
    "espnbet": "ESPN BET",
    "fanatics": "Fanatics",
    "betrivers": "BetRivers",
    "hardrockbet": "Hard Rock Bet",
    "bovada": "Bovada",
    "betonlineag": "BetOnline",
    "mybookieag": "MyBookie",
    "fliff": "Fliff",
    "prizepicks": "PrizePicks",
    "underdog": "Underdog",
    "kalshi": "Kalshi",
    "novig": "Novig",
    "prophetx": "ProphetX",
}

REGION_OPTIONS = ["us", "us2", "us_dfs", "us_ex", "eu"]

LOG_COLS = [
    "bet_id", "timestamp_utc", "event_id", "commence_time", "matchup",
    "player", "market", "side", "point", "pick", "def_mult", "best_book",
    "odds", "alert", "source", "true_prob", "model_prob", "sharp_prob",
    "book_implied", "edge_pct", "ev_pct", "stake", "closing_sharp_prob",
    "clv_pct",
]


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


def american_to_implied(odds):
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)


def american_to_decimal(odds):
    if odds < 0:
        return 1.0 + 100.0 / abs(odds)
    return 1.0 + odds / 100.0


def power_devig(over_odds, under_odds):
    """Removes vig with the Power method (handles favorite-longshot bias)."""
    p_over = american_to_implied(over_odds)
    p_under = american_to_implied(under_odds)
    if p_over + p_under <= 1.0:
        total = p_over + p_under
        return p_over / total, p_under / total
    low, high = 0.0, 10.0
    for _ in range(60):
        mid = (low + high) / 2.0
        if (p_over ** mid) + (p_under ** mid) > 1.0:
            low = mid
        else:
            high = mid
    k = (low + high) / 2.0
    return p_over ** k, p_under ** k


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


@st.cache_data(ttl=600)
def get_events(key, hours):
    now = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    r = requests.get(
        BASE + "/events",
        params={
            "apiKey": key,
            "commenceTimeFrom": now.strftime(fmt),
            "commenceTimeTo": (now + timedelta(hours=hours)).strftime(fmt),
        },
        timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError("HTTP " + str(r.status_code) + " " + r.text[:120])
    return r.json()


def fetch_event_odds(key, event_id, markets, regions):
    r = requests.get(
        BASE + "/events/" + event_id + "/odds",
        params={
            "apiKey": key,
            "regions": regions,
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
        df["pname"] = df["player_display_name"]
    else:
        df["pname"] = df["player_name"]
    df["pkey"] = df["pname"].map(norm)
    return df.sort_values(["season", "week"])


@st.cache_data(ttl=1800)
def load_projections(max_games):
    stats = get_stats()
    if stats is None:
        return None, None
    latest = int(stats["season"].max())
    cur = stats[stats["season"] == latest]
    cur = cur[cur["position"].isin(POSITIONS)]

    def_mult = {}
    for market, col in MARKET_COL.items():
        if col not in cur.columns:
            continue
        totals = (
            cur.groupby(["opponent_team", "position", "week"])[col]
            .sum().reset_index()
        )
        for pos in POSITIONS:
            sub = totals[totals["position"] == pos]
            league_avg = sub[col].mean()
            if pd.isna(league_avg) or league_avg <= 0:
                continue
            avgs = sub.groupby("opponent_team")[col].mean()
            for opp, allowed in avgs.items():
                raw = float(allowed / league_avg)
                def_mult[(opp, pos, market)] = round(
                    min(1.30, max(0.75, raw)), 3
                )

    profiles = {}
    for pkey, g in stats.groupby("pkey"):
        g = g.tail(max_games)
        if len(g) < 3:
            continue
        team = str(g.iloc[-1]["team"])
        pos = str(g.iloc[-1]["position"])
        w = np.exp(np.linspace(-1.0, 0.0, len(g)))
        w = w / w.sum()
        for market, col in MARKET_COL.items():
            if col not in g.columns:
                continue
            vals = g[col].fillna(0).values
            mean = float(np.sum(vals * w))
            var = float(np.sum(w * ((vals - mean) ** 2)))
            std = max(math.sqrt(var), mean * 0.25, 1.5)
            std = max(std, MIN_STD_DEV.get(col, 0.0))
            if mean > 0:
                profiles[(pkey, market)] = (mean, std, team, pos, len(g))
    return profiles, def_mult


def model_prob(profiles, defm, pkey, market, point, side,
               home_abbr, away_abbr, use_opp, filter_backups):
    prof = profiles.get((pkey, market))
    if not prof:
        return None, 1.0, 0
    mean, std, team, pos, n = prof
    col = MARKET_COL[market]
    if filter_backups and mean < MIN_VOLUME.get(col, 0.0):
        return None, 1.0, 0
    opp = None
    if team == home_abbr:
        opp = away_abbr
    elif team == away_abbr:
        opp = home_abbr
    mult = 1.0
    if use_opp and opp:
        mult = defm.get((opp, pos, market), 1.0)
    adj = mean * mult
    if col in COUNT_COLS:
        p_over = 1.0 - poisson_cdf(math.floor(point), adj)
    else:
        p_over = 1.0 - norm_cdf(point, adj, std * math.sqrt(mult))
    final = p_over if side == "Over" else 1.0 - p_over
    return final, mult, n


def evaluate_bet(target_odds, bankroll, p_model, sharp_side, sharp_opp, cfg):
    sharp_prob = None
    if sharp_side is not None and sharp_opp is not None:
        sharp_prob, _ = power_devig(sharp_side, sharp_opp)

    alert = "OK"
    w = cfg["model_weight"]
    if p_model is not None and sharp_prob is not None:
        true_prob = w * p_model + (1.0 - w) * sharp_prob
        source = "Blended " + str(int(w * 100)) + "/" + str(int((1 - w) * 100))
        gap = abs(p_model - sharp_prob)
        if gap >= cfg["alert_gap"]:
            who = "Model higher" if p_model > sharp_prob else "Sharp higher"
            alert = "ALERT " + str(round(gap * 100, 1)) + "% gap (" + who + ")"
    elif p_model is not None:
        true_prob = p_model
        source = "Model only"
        alert = "No sharp line"
    elif sharp_prob is not None:
        true_prob = sharp_prob
        source = "Sharp devig"
    else:
        return None

    implied = american_to_implied(target_odds)
    b = american_to_decimal(target_odds) - 1.0
    edge = true_prob - implied
    ev = true_prob * b - (1.0 - true_prob)
    if ev < cfg["min_ev"]:
        return None

    capped = min(true_prob, implied + cfg["edge_cap"])
    kelly = (capped * b - (1.0 - capped)) / b
    stake = bankroll * max(0.0, kelly) * cfg["kelly_fraction"]
    stake = min(stake, bankroll * cfg["max_bet_pct"])
    return {
        "alert": alert,
        "source": source,
        "true_prob": round(true_prob * 100, 2),
        "model_prob": None if p_model is None else round(p_model * 100, 2),
        "sharp_prob": None if sharp_prob is None else round(sharp_prob * 100, 2),
        "book_implied": round(implied * 100, 2),
        "edge_pct": round(edge * 100, 2),
        "ev_pct": round(ev * 100, 2),
        "stake": round(stake, 2),
    }


def scan_event(data, ev, profiles, defm, cfg, books_ok, use_sharp):
    plays = []
    hidden = 0
    home = ev["home_team"]
    away = ev["away_team"]
    h_abbr = TEAM_ABBR_MAP.get(home, "")
    a_abbr = TEAM_ABBR_MAP.get(away, "")
    matchup = away + " @ " + home

    grouped = defaultdict(lambda: defaultdict(dict))
    for bm in data.get("bookmakers", []):
        bkey = bm.get("key")
        for mkt in bm.get("markets", []):
            if mkt.get("key") not in MARKET_COL:
                continue
            for out in mkt.get("outcomes", []):
                who = out.get("description")
                side = out.get("name")
                point = to_num(out.get("point"))
                price = to_num(out.get("price"))
                if who and side in ("Over", "Under") and point is not None:
                    if price is not None and price != 0:
                        grouped[(mkt["key"], who, point)][bkey][side] = price

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    for (m_key, who, point), books in grouped.items():
        sharp = books.get(SHARP_BOOK, {}) if use_sharp else {}
        pkey = norm(who)
        for side in ("Over", "Under"):
            other = "Under" if side == "Over" else "Over"
            best_book = None
            best_price = None
            for bkey, sides in books.items():
                if bkey == SHARP_BOOK or bkey not in books_ok:
                    continue
                pr = sides.get(side)
                if pr is None:
                    continue
                if best_price is None or pr > best_price:
                    best_price = pr
                    best_book = bkey
            if best_book is None:
                continue
            p_model, mult, n = model_prob(
                profiles, defm, pkey, m_key, point, side,
                h_abbr, a_abbr, cfg["use_opp"], cfg["filter_backups"],
            )
            res = evaluate_bet(
                best_price, cfg["bankroll"], p_model,
                sharp.get(side), sharp.get(other), cfg,
            )
            if res is None:
                continue
            if cfg["require_sharp"] and res["sharp_prob"] is None:
                continue
            if cfg["hide_big"] and res["edge_pct"] > cfg["edge_cap"] * 100:
                hidden += 1
                continue
            plays.append({
                "bet_id": str(uuid.uuid4())[:8],
                "timestamp_utc": now,
                "event_id": ev["id"],
                "commence_time": ev.get("commence_time", ""),
                "matchup": matchup,
                "player": who,
                "market": m_key,
                "side": side,
                "point": point,
                "pick": side + " " + str(point),
                "def_mult": "%.2fx" % mult,
                "best_book": BOOK_DISPLAY_MAP.get(best_book, best_book),
                "odds": int(best_price),
                "closing_sharp_prob": "",
                "clv_pct": "",
                **res,
            })
    return plays, hidden


MARKET_SHORT = {
    "player_pass_yds": "pass yds",
    "player_rush_yds": "rush yds",
    "player_reception_yds": "rec yds",
    "player_receptions": "receptions",
    "player_pass_tds": "pass TDs",
}


def signal_text(r):
    a = str(r["alert"])
    if a.startswith("ALERT"):
        return a
    if a == "No sharp line":
        return "Model only (no sharp line)"
    if r["source"] == "Sharp devig":
        return "Sharp only"
    return "Agree: " + str(r["source"])


def fmt_odds(o):
    o = int(o)
    return ("+" if o > 0 else "") + str(o)


def pct1(x):
    if x is None or x != x:
        return "-"
    return str(round(float(x), 1))


def build_view(df, multi_game):
    rows = []
    for _, r in df.iterrows():
        row = {}
        row["Signal"] = signal_text(r)
        row["Play"] = (
            r["player"] + ": " + r["pick"] + " "
            + MARKET_SHORT.get(r["market"], r["market"])
        )
        if multi_game:
            row["Game"] = r["matchup"]
        row["Book"] = r["best_book"] + " " + fmt_odds(r["odds"])
        row["True vs book %"] = (
            pct1(r["true_prob"]) + " vs " + pct1(r["book_implied"])
        )
        row["Model / Sharp %"] = (
            pct1(r["model_prob"]) + " / " + pct1(r["sharp_prob"])
        )
        row["EV %"] = r["ev_pct"]
        row["Bet $"] = r["stake"]
        row["Def"] = r["def_mult"]
        rows.append(row)
    return pd.DataFrame(rows)


def finalize_plays(plays, cfg):
    df = pd.DataFrame(plays)
    notes = []
    if df.empty:
        return df, notes
    df = df.sort_values("ev_pct", ascending=False)
    if cfg["best_only"]:
        before = len(df)
        df = df.drop_duplicates(
            subset=["event_id", "player", "market"], keep="first"
        )
        dropped = before - len(df)
        if dropped:
            notes.append(
                str(dropped) + " overlapping line(s) removed (kept the best "
                "line per player and market)."
            )
    limit = cfg["bankroll"] * cfg["exposure_pct"]
    if cfg["stake_mode"] == "Flat stake":
        keep_n = int(limit // cfg["flat_stake"])
        left = len(df) - keep_n
        df = df.head(max(keep_n, 0)).copy()
        df["stake"] = cfg["flat_stake"]
        if left > 0:
            notes.append(
                str(left) + " more +EV play(s) not shown because your "
                "exposure cap only allows " + str(max(keep_n, 0))
                + " flat bet(s)."
            )
    else:
        total = float(df["stake"].sum())
        if total > limit and total > 0:
            scale = limit / total
            df = df.copy()
            df["stake"] = (df["stake"] * scale * 100).apply(math.floor) / 100.0
            notes.append(
                "Kelly stakes were scaled down to " + str(round(scale * 100))
                + "% so the total stays within your exposure cap."
            )
    return df, notes


def read_log():
    if os.path.exists(LOG_PATH):
        try:
            df = pd.read_csv(LOG_PATH, dtype=str).fillna("")
            for c in LOG_COLS:
                if c not in df.columns:
                    df[c] = ""
            return df[LOG_COLS]
        except Exception:
            pass
    return pd.DataFrame(columns=LOG_COLS)


def append_log(plays):
    new = pd.DataFrame(plays)
    for c in LOG_COLS:
        if c not in new.columns:
            new[c] = ""
    new = new[LOG_COLS].astype(str)
    merged = pd.concat([read_log(), new], ignore_index=True)
    keys = ["event_id", "player", "market", "side", "point", "best_book"]
    merged = merged.drop_duplicates(subset=keys, keep="first")
    merged.to_csv(LOG_PATH, index=False)
    return len(merged)


def pending_rows(df):
    return df[df["clv_pct"].fillna("") == ""]


def update_clv(key, df):
    pend = pending_rows(df)
    for event_id, grp in pend.groupby("event_id"):
        markets = ",".join(grp["market"].unique())
        try:
            data, info = fetch_event_odds(key, event_id, markets, "eu")
        except Exception:
            continue
        lines = defaultdict(dict)
        for bm in data.get("bookmakers", []):
            if bm.get("key") != SHARP_BOOK:
                continue
            for mkt in bm.get("markets", []):
                for out in mkt.get("outcomes", []):
                    pt = to_num(out.get("point"))
                    pr = to_num(out.get("price"))
                    k = (mkt.get("key"), out.get("description"), pt)
                    if pr:
                        lines[k][out.get("name")] = pr
        for idx, row in grp.iterrows():
            sides = lines.get(
                (row["market"], row["player"], to_num(row["point"])), {}
            )
            other = "Under" if row["side"] == "Over" else "Over"
            if row["side"] in sides and other in sides:
                close, _ = power_devig(sides[row["side"]], sides[other])
                bet_imp = american_to_implied(float(row["odds"]))
                df.at[idx, "closing_sharp_prob"] = str(round(close * 100, 2))
                df.at[idx, "clv_pct"] = str(
                    round((close - bet_imp) / bet_imp * 100, 2)
                )
    df.to_csv(LOG_PATH, index=False)
    return df


with st.expander("Settings", expanded=False):
    a, b = st.columns(2)
    bankroll = a.number_input(
        "Bankroll ($)", min_value=10.0, value=100.0, step=50.0
    )
    kelly_fraction = b.number_input(
        "Kelly fraction (Kelly mode only)", min_value=0.05, max_value=1.0,
        value=0.25, step=0.05
    )
    c, d = st.columns(2)
    min_ev = c.number_input(
        "Minimum EV (%)", min_value=0.0, value=2.0, step=0.5
    )
    edge_cap = d.number_input(
        "Max edge cap (%)", min_value=5.0, value=15.0, step=1.0
    )
    e, f = st.columns(2)
    max_bet = e.number_input(
        "Max single bet, Kelly mode (% of bankroll)", min_value=0.1,
        value=3.0, step=0.5
    )
    hours = int(f.number_input(
        "Kickoff window (hours)", min_value=1, max_value=168,
        value=48, step=6
    ))
    stake_mode = st.selectbox(
        "Stake method", ["Flat stake", "Kelly (capped)"], index=0
    )
    g1, g2 = st.columns(2)
    flat_stake = g1.number_input(
        "Flat stake ($)", min_value=1.0, value=5.0, step=1.0
    )
    exposure_pct = g2.number_input(
        "Max total exposure (% of bankroll)", min_value=1.0,
        value=20.0, step=5.0
    )
    require_sharp = st.checkbox(
        "Require a sharp line (hide Model-only plays)", value=False
    )
    best_only = st.checkbox(
        "Keep only the best line per player and market", value=True
    )
    show_all_cols = st.checkbox("Show all columns", value=False)
    model_weight = st.slider("Projection model weight (%)", 0, 100, 60) / 100.0
    alert_gap = st.slider("Disagreement alert (%)", 2, 20, 8) / 100.0
    use_opp = st.checkbox("Opponent defense adjustment", value=True)
    filter_backups = st.checkbox("Filter out low-volume backups", value=True)
    hide_big = st.checkbox(
        "Hide plays above the edge cap (instead of only capping the bet)",
        value=True,
    )
    use_sharp = st.checkbox(
        "Use Pinnacle as the sharp reference (needs the eu region)",
        value=True,
    )
    my_books = st.multiselect(
        "My books / apps",
        options=list(BOOK_DISPLAY_MAP.keys()),
        default=["draftkings", "fanduel", "betmgm", "caesars"],
        format_func=lambda k: BOOK_DISPLAY_MAP[k],
    )
    regions = st.multiselect(
        "Regions to request (each one costs credits)",
        REGION_OPTIONS, default=["us"],
    )
    mk_sel = st.multiselect(
        "Prop markets", list(MARKET_COL.keys()), default=DEFAULT_MARKETS
    )

cfg = {
    "bankroll": bankroll,
    "kelly_fraction": kelly_fraction,
    "min_ev": min_ev / 100.0,
    "edge_cap": edge_cap / 100.0,
    "max_bet_pct": max_bet / 100.0,
    "model_weight": model_weight,
    "alert_gap": alert_gap,
    "use_opp": use_opp,
    "filter_backups": filter_backups,
    "hide_big": hide_big,
    "require_sharp": require_sharp,
    "best_only": best_only,
    "stake_mode": stake_mode,
    "flat_stake": flat_stake,
    "exposure_pct": exposure_pct / 100.0,
}
if require_sharp and not use_sharp:
    st.warning(
        "Turn on the Pinnacle option in Settings, or no plays can show "
        "while Require a sharp line is on."
    )
regions_final = list(regions)
if use_sharp and "eu" not in regions_final:
    regions_final.append("eu")

tab_scan, tab_clv = st.tabs(["Live +EV scanner", "CLV tracker"])

with tab_scan:
    try:
        events = get_events(KEY, hours)
    except Exception as err:
        events = []
        st.error("Could not load games: " + str(err))
    if not events:
        st.info("No games found in the kickoff window.")
    else:
        labels = [
            ev["away_team"] + " @ " + ev["home_team"]
            + " (" + str(ev.get("commence_time", ""))[:16] + ")"
            for ev in events
        ]
        picked = st.multiselect(
            "Games to scan (each game costs credits)",
            range(len(events)),
            default=[0],
            format_func=lambda i: labels[i],
        )
        cost_each = len(mk_sel) * len(regions_final)
        st.caption(
            "Estimated cost: " + str(len(picked)) + " game(s) x "
            + str(len(mk_sel)) + " markets x " + str(len(regions_final))
            + " regions = " + str(len(picked) * cost_each)
            + " credits. The free plan has 500 a month."
        )

        if "odds_data" not in st.session_state:
            st.session_state["odds_data"] = {}
        store = st.session_state["odds_data"]

        b1, b2 = st.columns(2)
        if b1.button("Fetch odds (uses credits)"):
            if not picked or not mk_sel or not regions_final:
                st.warning("Pick a game, a market, and a region.")
            elif not my_books:
                st.warning("Pick at least one book in Settings.")
            else:
                for i in picked:
                    ev = events[i]
                    try:
                        data, info = fetch_event_odds(
                            KEY, ev["id"], ",".join(mk_sel),
                            ",".join(regions_final),
                        )
                        store[ev["id"]] = (data, info, ev)
                    except Exception as err:
                        st.error("Fetch failed for " + labels[i] + ": " + str(err))
        if b2.button("Clear fetched data"):
            st.session_state["odds_data"] = {}
            st.rerun()

        if not store:
            st.info(
                "Pick a game and tap Fetch odds. Fetched data stays on this "
                "page, so changing settings does not use more credits."
            )
        else:
            profiles, defm = load_projections(17)
            if profiles is None:
                st.error("Could not load player stats right now.")
                st.stop()
            all_plays = []
            hidden_total = 0
            remaining = None
            for ev_id, (data, info, ev) in store.items():
                got, hid = scan_event(
                    data, ev, profiles, defm, cfg, my_books, use_sharp
                )
                all_plays.extend(got)
                hidden_total += hid
                remaining = info.get("remaining") or remaining

            if remaining is not None:
                st.caption("Credits remaining (as of last fetch): " + str(remaining))
            if hidden_total:
                st.caption(
                    str(hidden_total) + " play(s) hidden because the edge was "
                    "above your cap. Edges that large usually mean the model "
                    "is off, not the book."
                )
            df, notes = finalize_plays(all_plays, cfg) if all_plays else (
                pd.DataFrame(), []
            )
            for note in notes:
                st.caption(note)
            if df.empty and all_plays:
                st.info(
                    "Plays were found, but your exposure cap leaves no room "
                    "for even one bet. Raise the exposure % or the bankroll "
                    "in Settings."
                )
            elif df.empty:
                st.info("No +EV props met your thresholds across your books.")
            else:
                only_alerts = st.checkbox("Show disagreement alerts only")
                if only_alerts:
                    df = df[df["alert"].str.contains("ALERT")]
                m1, m2, m3 = st.columns(3)
                m1.metric("+EV plays", len(df))
                if len(df) > 0:
                    m2.metric("Top EV", "+" + str(df["ev_pct"].max()) + "%")
                    m3.metric(
                        "Total stake",
                        "$" + str(round(df["stake"].sum(), 2))
                        + " of $" + str(round(bankroll * cfg["exposure_pct"], 2)),
                    )
                with st.expander("How to read the alerts and columns"):
                    st.markdown(
                        "**Signal column**\n"
                        "- **ALERT x% gap (Model higher / Sharp higher):** "
                        "my projection and Pinnacle's price disagree by at "
                        "least your alert setting. Pinnacle is usually the "
                        "sharper of the two, so a gap more often means the "
                        "model is missing something (an injury, a changed "
                        "role, the game plan) than that Pinnacle is wrong. "
                        "Check the player's status before trusting it. "
                        "'Model higher' means the model thinks your pick is "
                        "more likely than Pinnacle does.\n"
                        "- **Agree: Blended 60/40:** the model and Pinnacle "
                        "are within your alert setting, and the true chance "
                        "is a 60/40 mix of the two. These are the most "
                        "reliable rows.\n"
                        "- **Model only (no sharp line):** Pinnacle has no "
                        "line at this number, so the chance comes from the "
                        "model alone. These are the least reliable rows. "
                        "Tick 'Require a sharp line' to hide them.\n"
                        "- **Sharp only:** no projection exists for the "
                        "player, so the chance comes from Pinnacle alone.\n\n"
                        "**Other columns**\n"
                        "- **True vs book %:** the estimated true chance of "
                        "your pick, next to the break-even chance built into "
                        "the book's price. The gap between them is the edge.\n"
                        "- **Model / Sharp %:** the model's chance and "
                        "Pinnacle's chance with the vig removed.\n"
                        "- **EV %:** expected profit per $1 bet if the true "
                        "chance is right. A 10% EV on a $5 bet is about 50 "
                        "cents on average, and it is only as good as the "
                        "estimate behind it.\n"
                        "- **Bet $:** your stake under the chosen stake "
                        "method, after the exposure cap.\n"
                        "- **Def:** the opponent defense multiplier. 1.10x "
                        "means they allow about 10% more than average to that "
                        "position, and below 1.00x means a tougher defense."
                    )
                if show_all_cols:
                    show_cols = [
                        "alert", "matchup", "player", "market", "pick",
                        "def_mult", "best_book", "odds", "true_prob",
                        "model_prob", "sharp_prob", "edge_pct", "ev_pct",
                        "stake", "source",
                    ]
                    st.dataframe(
                        df[show_cols], use_container_width=True,
                        hide_index=True,
                    )
                else:
                    multi = df["matchup"].nunique() > 1
                    st.dataframe(
                        build_view(df, multi), use_container_width=True,
                        hide_index=True,
                    )
                                if st.button("Log these plays (CLV tracker and My Picks)"):
                    recs = df.to_dict("records")
                    total = append_log(recs)
                    try:
                        from picks_sync import sync_edge_plays

                        added = sync_edge_plays(
                            recs, get_stats(), profiles, TEAM_ABBR_MAP
                        )
                        extra = " Added " + str(added) + " new pick(s) to My Picks."
                    except Exception as err:
                        extra = " My Picks sync failed: " + str(err)
                    st.success(
                        "Logged. The tracker now holds " + str(total)
                        + " rows." + extra
                    )

with tab_clv:
    st.subheader("Closing line value (CLV)")
    st.write(
        "Run the update right before kickoff. It fetches Pinnacle's closing "
        "line for your logged plays and measures whether you beat it."
    )
    log_df = read_log()
    if log_df.empty:
        st.info("No logged plays yet. Scan a game and log plays first.")
    else:
        pend = pending_rows(log_df)
        n_events = pend["event_id"].nunique()
        n_cost = 0
        for _, grp in pend.groupby("event_id"):
            n_cost += grp["market"].nunique()
        st.caption(
            str(len(pend)) + " play(s) waiting on closing lines across "
            + str(n_events) + " game(s). Updating costs about "
            + str(n_cost) + " credits (eu region)."
        )
        if st.button("Fetch closing lines and calculate CLV (uses credits)"):
            with st.spinner("Fetching closing lines..."):
                log_df = update_clv(KEY, log_df)
        scored = log_df[pd.to_numeric(log_df["clv_pct"], errors="coerce").notna()]
        if not scored.empty:
            vals = scored["clv_pct"].astype(float)
            k1, k2, k3 = st.columns(3)
            k1.metric("Graded plays", len(scored))
            k2.metric("Average CLV", str(round(vals.mean(), 2)) + "%")
            k3.metric("Positive CLV rate", str(round((vals > 0).mean() * 100, 1)) + "%")
        view = [
            "timestamp_utc", "matchup", "player", "pick", "def_mult",
            "best_book", "odds", "book_implied", "closing_sharp_prob",
            "clv_pct", "ev_pct", "stake", "source",
        ]
        st.dataframe(log_df[view], use_container_width=True, hide_index=True)
        st.download_button(
            "Download log backup (CSV)",
            log_df.to_csv(index=False),
            file_name="nfl_ev_log.csv",
            mime="text/csv",
        )
        st.caption(
            "The log is saved on the app's server, which the free hosting "
            "can erase when the app restarts. Download a backup now and then."
        )
