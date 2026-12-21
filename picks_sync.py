"""Sends Edge Finder plays to the My Picks page's picks file."""

import os
from datetime import datetime

import pandas as pd

PICKS_FILE = "picks.csv"
COLS = [
    "id", "added", "game", "player", "pkey", "stat", "col", "line",
    "side", "opp", "season", "prior", "mkt_over", "ref",
]

MARKET_STAT = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receiving_receptions",
    "player_pass_tds": "passing_touchdowns",
}
MARKET_COL = {
    "player_pass_yds": "passing_yards",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_pass_tds": "passing_tds",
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


def load_picks():
    if os.path.exists(PICKS_FILE):
        try:
            df = pd.read_csv(PICKS_FILE, dtype=str).fillna("")
        except Exception:
            df = pd.DataFrame(columns=COLS)
    else:
        df = pd.DataFrame(columns=COLS)
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df[COLS]


def sync_edge_plays(plays, stats, profiles, team_abbr):
    """Adds Edge Finder plays to My Picks. Returns how many were new."""
    latest = int(stats["season"].max())
    picks = load_picks()
    now = datetime.now()
    new_rows = []
    for i, p in enumerate(plays):
        market = p["market"]
        col = MARKET_COL.get(market)
        if not col:
            continue
        pkey = norm(p["player"])
        parts = str(p["matchup"]).split(" @ ")
        away = team_abbr.get(parts[0], "")
        home = team_abbr.get(parts[-1], "")
        opp = ""
        prof = profiles.get((pkey, market))
        if prof:
            team = prof[2]
            if team == home:
                opp = away
            elif team == away:
                opp = home
        prior = 0
        if opp and col in stats.columns:
            g = stats[stats["pkey"] == pkey]
            g = g[g["opponent_team"] == opp]
            prior = len(g[g["season"] == latest])
        sp = to_num(p.get("sharp_prob"))
        mkt = ""
        if sp is not None:
            over_prob = sp if p["side"] == "Over" else 100.0 - sp
            mkt = str(round(over_prob))
        row = {
            "id": now.strftime("%Y%m%d%H%M%S%f") + "e" + str(i),
            "added": now.strftime("%b %d %H:%M"),
            "game": str(p["matchup"]),
            "player": str(p["player"]),
            "pkey": pkey,
            "stat": MARKET_STAT[market],
            "col": col,
            "line": str(p["point"]),
            "side": str(p["side"]),
            "opp": opp,
            "season": str(latest),
            "prior": str(prior),
            "mkt_over": mkt,
            "ref": str(p.get("bet_id", "")),
        }
        same = picks[
            (picks["pkey"] == row["pkey"])
            & (picks["stat"] == row["stat"])
            & (picks["line"] == row["line"])
            & (picks["side"] == row["side"])
            & (picks["prior"] == row["prior"])
            & (picks["season"] == row["season"])
        ]
        if len(same) > 0:
            continue
        picks = pd.concat([picks, pd.DataFrame([row])], ignore_index=True)
        new_rows.append(row)
    if new_rows:
        picks.to_csv(PICKS_FILE, index=False)
    return len(new_rows)
