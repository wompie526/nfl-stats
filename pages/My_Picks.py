import os
from datetime import date, datetime

import nflreadpy as nfl
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="My Picks", layout="wide")
st.title("My Picks")

KEY = st.secrets.get("SGO_KEY", "")
API = "https://api.sportsgameodds.com/v2/events"
PICKS_FILE = "picks.csv"
COLS = [
    "id", "added", "game", "player", "pkey", "stat", "col", "line",
    "side", "opp", "season", "prior", "mkt_over", "ref",
]
EDGE_LOG = "nfl_ev_log.csv"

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


def team_name(ev, side):
    t = ev.get("teams", {}).get(side, {})
    n = t.get("names", {})
    return n.get("long") or n.get("short") or side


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


@st.cache_data(ttl=1800)
def get_stats():
    today = date.today()
    cur = today.year if today.month >= 9 else today.year - 1
    frames = []
    for s in [cur, cur - 1, cur - 2]:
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
    return df


def load_picks():
    df = pd.DataFrame(columns=COLS)
    if os.path.exists(PICKS_FILE):
        try:
            df = pd.read_csv(PICKS_FILE, dtype=str).fillna("")
        except Exception:
            df = pd.DataFrame(columns=COLS)
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df[COLS]


def clv_map():
    """Closing line value from the Edge Finder log, keyed by bet id."""
    out = {}
    if os.path.exists(EDGE_LOG):
        try:
            d = pd.read_csv(EDGE_LOG, dtype=str).fillna("")
            for _, r in d.iterrows():
                if r.get("clv_pct", "") != "":
                    out[r["bet_id"]] = r["clv_pct"]
        except Exception:
            pass
    return out


def save_picks(df):
    df.to_csv(PICKS_FILE, index=False)


def build_rows(ev):
    players = ev.get("players", {})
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

        under = all_odds.get(oid.replace("-over", "-under")) or {}
        over_books = o.get("byBookmaker") or {}
        under_books = under.get("byBookmaker") or {}
        lines = {}
        for book, b in over_books.items():
            lines[book] = to_num(b.get("overUnder"))
        valid = [v for v in lines.values() if v is not None]
        line = to_num(o.get("bookOverUnder") or o.get("fairOverUnder"))
        if valid:
            line = max(set(valid), key=valid.count)

        probs = []
        for book, b in over_books.items():
            if lines.get(book) != line:
                continue
            po = to_prob(b.get("odds"))
            pu = to_prob((under_books.get(book) or {}).get("odds"))
            if po is not None and pu is not None:
                probs.append(po / (po + pu))
        mkt = None
        if probs:
            mkt = round(100.0 * sum(probs) / len(probs))

        rows.append({
            "player": pname,
            "pkey": norm(pname),
            "stat": o.get("statID"),
            "line": line,
            "mkt": mkt,
        })
    return rows


stats = get_stats()
if stats is None:
    st.error("Could not load player stats right now. Try again soon.")
    st.stop()

latest = int(stats["season"].max())
recent = stats.sort_values(["season", "week"])
cur_team = recent.groupby("pkey")["team"].last()


def grade(r):
    col = r["col"]
    if not col or col not in stats.columns:
        return None, "No stats map"
    if not r["opp"]:
        return None, "No opponent"
    try:
        season = int(r["season"])
        prior = int(r["prior"])
        line = float(r["line"])
    except Exception:
        return None, "Bad data"
    g = stats[stats["pkey"] == r["pkey"]]
    g = g[g["opponent_team"] == r["opp"]]
    g = g[g["season"] == season].sort_values("week")
    if len(g) <= prior:
        return None, "Pending"
    val = g.iloc[prior][col]
    if val is None or val != val:
        return None, "Pending"
    if val == line:
        return val, "Push"
    over_hit = val > line
    if r["side"] == "Over":
        win = over_hit
    else:
        win = not over_hit
    if win:
        return val, "Win"
    return val, "Loss"


tab_add, tab_res = st.tabs(["Add picks", "My picks and results"])

with tab_add:
    if not KEY:
        st.warning("Add SGO_KEY under Settings > Secrets to load props.")
    else:
        if st.button("Refresh odds"):
            get_events.clear()
            st.rerun()
        try:
            events = get_events(KEY)
        except Exception as e:
            events = []
            st.error("Could not load odds: " + str(e))
        if not events:
            st.info("No games with odds right now.")
        else:
            labels = []
            for e in events:
                labels.append(
                    team_name(e, "away") + " @ " + team_name(e, "home")
                )
            gi = st.selectbox(
                "Game", range(len(events)), format_func=lambda i: labels[i]
            )
            ev = events[gi]
            rows = build_rows(ev)
            keys = [r["pkey"] for r in rows]
            tcount = pd.Series(keys).map(cur_team).dropna().value_counts()
            two = list(tcount.index[:2])

            stat_names = sorted({r["stat"] for r in rows if r["stat"]})
            mapped = [s for s in stat_names if s in STAT_MAP]
            if not mapped:
                st.warning("No gradable props for this game yet.")
            else:
                stat_sel = st.selectbox("Stat", mapped)
                cands = [
                    r for r in rows
                    if r["stat"] == stat_sel and r["line"] is not None
                ]

                def lab(i):
                    c = cands[i]
                    txt = c["player"] + " | line " + str(c["line"])
                    if c["mkt"] is not None:
                        txt = txt + " | market over " + str(c["mkt"]) + "%"
                    return txt

                pi = st.selectbox(
                    "Player", range(len(cands)), format_func=lab
                )
                side = st.radio(
                    "Your pick", ["Over", "Under"], horizontal=True
                )
                if st.button("Add pick"):
                    c = cands[pi]
                    team = cur_team.get(c["pkey"])
                    opp = ""
                    if len(two) == 2 and team in two:
                        opp = two[1] if team == two[0] else two[0]
                    col = STAT_MAP[stat_sel]
                    prior = 0
                    if opp and col in stats.columns:
                        g = stats[stats["pkey"] == c["pkey"]]
                        g = g[g["opponent_team"] == opp]
                        prior = len(g[g["season"] == latest])
                    mkt = ""
                    if c["mkt"] is not None:
                        mkt = str(c["mkt"])
                    now = datetime.now()
                    new = {
                        "id": now.strftime("%Y%m%d%H%M%S%f"),
                        "added": now.strftime("%b %d %H:%M"),
                        "game": labels[gi],
                        "player": c["player"],
                        "pkey": c["pkey"],
                        "stat": stat_sel,
                        "col": col,
                        "line": str(c["line"]),
                        "side": side,
                        "opp": opp,
                        "season": str(latest),
                        "prior": str(prior),
                        "mkt_over": mkt,
                        "ref": "",
                    }
                    picks = load_picks()
                    same = picks[
                        (picks["pkey"] == new["pkey"])
                        & (picks["stat"] == new["stat"])
                        & (picks["line"] == new["line"])
                        & (picks["side"] == new["side"])
                        & (picks["prior"] == new["prior"])
                        & (picks["season"] == new["season"])
                    ]
                    if len(same) > 0:
                        st.info("You already added that pick.")
                    else:
                        picks = pd.concat(
                            [picks, pd.DataFrame([new])], ignore_index=True
                        )
                        save_picks(picks)
                        msg = side + " " + str(c["line"]) + " added for "
                        st.success(msg + c["player"])
                if len(two) < 2:
                    st.caption(
                        "Could not tell both teams, so some picks may "
                        "not be gradable."
                    )

with tab_res:
    picks = load_picks()
    if picks.empty:
        st.info("No picks yet. Add some in the first tab.")
    else:
        out = []
        clvs = clv_map()
        for _, r in picks.iterrows():
            val, result = grade(r)
            m = to_num(r["mkt_over"])
            mside = None
            if m is not None:
                mside = m if r["side"] == "Over" else 100 - m
            out.append({
                "Added": r["added"],
                "Player": r["player"],
                "Stat": r["stat"],
                "Side": r["side"],
                "Pick": r["side"] + " " + r["line"],
                "Opp": r["opp"],
                "Actual": val,
                "Result": result,
                "Mkt % for pick": mside,
                "Source": "Edge Finder" if r["ref"] else "Manual",
                "CLV %": to_num(clvs.get(r["ref"])) if r["ref"] else None,
                "id": r["id"],
            })
        res = pd.DataFrame(out)

        decided = res[res["Result"].isin(["Win", "Loss"])]
        wins = int((decided["Result"] == "Win").sum())
        losses = int((decided["Result"] == "Loss").sum())
        pushes = int((res["Result"] == "Push").sum())
        pending = int((res["Result"] == "Pending").sum())

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Record W-L-P", str(wins) + "-" + str(losses) + "-" + str(pushes))
        if wins + losses > 0:
            c2.metric("Win %", str(round(100.0 * wins / (wins + losses))) + "%")
        else:
            c2.metric("Win %", "-")
        c3.metric("Pending", pending)
        c4.metric("Total picks", len(res))
        clv_vals = res["CLV %"].dropna()
        if len(clv_vals) > 0:
            c5.metric("Avg CLV", str(round(float(clv_vals.mean()), 2)) + "%")
        else:
            c5.metric("Avg CLV", "-")

        known = decided[decided["Mkt % for pick"].notna()]
        if len(known) > 0:
            exp = round(known["Mkt % for pick"].sum() / 100.0, 1)
            act = int((known["Result"] == "Win").sum())
            st.info(
                "The market's odds expected about " + str(exp)
                + " wins from your " + str(len(known))
                + " graded picks. You hit " + str(act) + "."
            )

        show = [
            "Added", "Player", "Stat", "Pick", "Opp", "Actual",
            "Result", "Mkt % for pick", "CLV %", "Source",
        ]
        cfg = {
            "Mkt % for pick": st.column_config.NumberColumn(
                "Mkt % for pick", format="%.0f%%"
            ),
            "CLV %": st.column_config.NumberColumn(
                "CLV %", format="%.1f%%"
            ),
        }
        st.dataframe(
            res[show],
            use_container_width=True,
            hide_index=True,
            column_config=cfg,
        )

        if len(decided) > 0:
            d = decided.copy()
            d["Win"] = (d["Result"] == "Win").astype(int)
            for key in ["Stat", "Side"]:
                tbl = d.groupby(key)["Win"].agg(["sum", "count"])
                tbl.columns = ["Wins", "Picks"]
                tbl["Win %"] = (100.0 * tbl["Wins"] / tbl["Picks"]).round(0)
                st.caption("By " + key.lower())
                st.dataframe(tbl, use_container_width=True)

        st.divider()
        names = {}
        for _, r in res.iterrows():
            names[r["id"]] = r["Player"] + " - " + r["Pick"] + " (" + r["Stat"] + ")"
        del_id = st.selectbox(
            "Remove a pick", list(names.keys()), format_func=lambda k: names[k]
        )
        if st.button("Remove selected pick"):
            save_picks(picks[picks["id"] != del_id])
            st.rerun()
        sure = st.checkbox("I want to clear all my picks")
        if sure and st.button("Clear all picks"):
            save_picks(pd.DataFrame(columns=COLS))
            st.rerun()

    st.divider()
    st.subheader("Backup")
    picks = load_picks()
    st.download_button(
        "Download picks backup (CSV)",
        picks.to_csv(index=False),
        file_name="my_picks.csv",
        mime="text/csv",
    )
    up = st.file_uploader("Restore from a backup file", type="csv")
    if up is not None and st.button("Restore picks"):
        try:
            back = pd.read_csv(up, dtype=str).fillna("")
            for c in COLS:
                if c not in back.columns:
                    back[c] = ""
            merged = pd.concat([picks, back[COLS]], ignore_index=True)
            merged = merged.drop_duplicates(subset="id")
            save_picks(merged)
            st.rerun()
        except Exception as e:
            st.error("Could not read that file: " + str(e))
    st.caption(
        "Picks are saved on the app's server. The free hosting can erase "
        "them when the app restarts, so download a backup now and then. "
        "Anyone with your app link can see and edit picks, so keep the "
        "link private."
    )
