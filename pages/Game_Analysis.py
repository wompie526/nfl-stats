from datetime import date

import nflreadpy as nfl
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Game Analysis", layout="wide")
st.title("Game Analysis")

POS = ["QB", "RB", "WR", "TE"]
PTS = "fantasy_points_ppr"
FLIP = ["Sack rate", "Turnover rate"]


def ordn(n):
    n = int(n)
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return str(n) + suf


def recent_weeks(df, team_col, n):
    w = df[[team_col, "week"]].drop_duplicates()
    w = w.sort_values([team_col, "week"]).groupby(team_col).tail(n)
    return df.merge(w, on=[team_col, "week"])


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
    return df


def summarize(p, col):
    g = p.groupby(col)
    out = pd.DataFrame({
        "EPA/play": g["epa"].mean(),
        "Success rate": g["success"].mean(),
        "Yds/play": g["yards_gained"].mean(),
        "Explosive rate": g["explosive"].mean(),
        "Turnover rate": g["turnover"].mean(),
    })
    is_pass = p["play_type"] == "pass"
    is_run = p["play_type"] == "run"
    out["Pass EPA"] = p[is_pass].groupby(col)["epa"].mean()
    out["Rush EPA"] = p[is_run].groupby(col)["epa"].mean()
    out["Sack rate"] = p[is_pass].groupby(col)["sack"].mean()
    return out


@st.cache_data(ttl=3600)
def get_team_tables(season):
    pbp = nfl.load_pbp([season]).to_pandas()
    pbp = pbp[pbp["season_type"] == "REG"]
    pbp = pbp[pbp["play_type"].isin(["pass", "run"])]
    keep = pbp["epa"].notna() & pbp["posteam"].notna()
    keep = keep & pbp["defteam"].notna()
    pbp = pbp[keep].copy()
    pbp["turnover"] = pbp["interception"].fillna(0)
    pbp["turnover"] += pbp["fumble_lost"].fillna(0)
    pbp["explosive"] = (pbp["yards_gained"] >= 20).astype(int)
    result = {}
    result["Full season"] = (
        summarize(pbp, "posteam"), summarize(pbp, "defteam")
    )
    off5 = recent_weeks(pbp, "posteam", 5)
    def5 = recent_weeks(pbp, "defteam", 5)
    result["Last 5 games"] = (
        summarize(off5, "posteam"), summarize(def5, "defteam")
    )
    return result


def rank_off(df):
    r = pd.DataFrame(index=df.index)
    for m in df.columns:
        r[m] = df[m].rank(ascending=(m in FLIP), method="min")
    return r


def rank_def(df):
    r = pd.DataFrame(index=df.index)
    for m in df.columns:
        r[m] = df[m].rank(ascending=(m not in FLIP), method="min")
    return r


def edge_label(o_rank, d_rank):
    gap = d_rank - o_rank
    if gap >= 8:
        return "Offense (clear)"
    if gap >= 4:
        return "Offense (slight)"
    if gap <= -8:
        return "Defense (clear)"
    if gap <= -4:
        return "Defense (slight)"
    return "Even"


def edge_words(o_rank, d_rank):
    lab = edge_label(o_rank, d_rank)
    words = {
        "Offense (clear)": "a clear edge for the offense",
        "Offense (slight)": "a slight edge for the offense",
        "Defense (clear)": "a clear edge for the defense",
        "Defense (slight)": "a slight edge for the defense",
        "Even": "about even",
    }
    return words[lab]


stats = get_stats()
if stats is None:
    st.error("Could not load player stats right now. Try again soon.")
    st.stop()

latest = int(stats["season"].max())
try:
    tables = get_team_tables(latest)
except Exception as e:
    st.error("Could not load play-by-play data: " + str(e))
    st.stop()

mode = st.radio(
    "Sample", ["Full season", "Last 5 games"], horizontal=True
)
n_games = 5 if mode == "Last 5 games" else 0
off, dfn = tables[mode]
orank = rank_off(off)
drank = rank_def(dfn)


def pos_tables(n):
    s = stats[stats["season"] == latest]
    s = s[s["position"].isin(POS)]
    src_o = recent_weeks(s, "team", n) if n else s
    o = src_o.groupby(["team", "week", "position"])[PTS].sum()
    o_pg = o.groupby(["team", "position"]).mean().unstack()
    src_d = recent_weeks(s, "opponent_team", n) if n else s
    d = src_d.groupby(["opponent_team", "week", "position"])[PTS].sum()
    d_pg = d.groupby(["opponent_team", "position"]).mean().unstack()
    return o_pg, d_pg


off_pg, def_pg = pos_tables(n_games)
off_rk = off_pg.rank(ascending=False, method="min")
def_rk = def_pg.rank(ascending=False, method="min")

teams = sorted(
    set(off.index) & set(off_pg.index) & set(dfn.index) & set(def_pg.index)
)
if len(teams) < 2:
    st.error("Not enough team data yet.")
    st.stop()

c1, c2 = st.columns(2)
away = c1.selectbox("Away team", teams, index=0)
home = c2.selectbox("Home team", teams, index=1)
if away == home:
    st.warning("Pick two different teams.")
    st.stop()

st.caption(
    "Based on the " + str(latest) + " regular season (" + mode.lower()
    + "). Rank 1 = best for offense and defense stats, and 1 = softest "
    "(allows the most points) for position matchups."
)


def key_players(team, pos):
    s = stats[stats["season"] == latest]
    s = s[(s["team"] == team) & (s["position"] == pos)]
    if n_games:
        s = recent_weeks(s, "team", n_games)
    g = s.groupby("pname")[PTS].agg(["mean", "count"])
    g = g[g["count"] >= 2].sort_values("mean", ascending=False).head(2)
    parts = []
    for name, row in g.iterrows():
        parts.append(name + " (" + str(round(row["mean"], 1)) + ")")
    return ", ".join(parts)


def matchup_table(oteam, dteam):
    rows = []
    for m in off.columns:
        o_r = orank.loc[oteam, m]
        d_r = drank.loc[dteam, m]
        if o_r != o_r or d_r != d_r:
            continue
        rows.append({
            "Stat": m,
            oteam + " offense": round(off.loc[oteam, m], 3),
            "Off rank": int(o_r),
            dteam + " defense": round(dfn.loc[dteam, m], 3),
            "Def rank": int(d_r),
            "Edge": edge_label(o_r, d_r),
        })
    return pd.DataFrame(rows)


def offense_story(oteam, dteam):
    def rk(m):
        return int(orank.loc[oteam, m]), int(drank.loc[dteam, m])

    o1, d1 = rk("EPA/play")
    o2, d2 = rk("Pass EPA")
    o3, d3 = rk("Rush EPA")
    o4, d4 = rk("Sack rate")
    txt = (
        "Overall, " + oteam + " ranks " + ordn(o1) + " in EPA per play "
        "and " + dteam + "'s defense ranks " + ordn(d1) + ", which is "
        + edge_words(o1, d1) + ". "
    )
    pass_gap = d2 - o2
    rush_gap = d3 - o3
    txt += (
        "Passing: " + oteam + " is " + ordn(o2) + " against a "
        + dteam + " pass defense ranked " + ordn(d2) + ". "
        "Rushing: " + oteam + " is " + ordn(o3) + " against a run defense "
        "ranked " + ordn(d3) + ". "
    )
    if pass_gap > rush_gap + 3:
        txt += "The better path looks like the passing game. "
    elif rush_gap > pass_gap + 3:
        txt += "The better path looks like the run game. "
    else:
        txt += "Neither the pass nor the run stands out as the better path. "
    txt += (
        "Protection vs pass rush: " + oteam + " is " + ordn(o4)
        + " at avoiding sacks and " + dteam + " is " + ordn(d4)
        + " at getting them."
    )
    return txt, d1 - o1


def pos_rows(oteam, dteam):
    n_o = len(off_pg)
    n_d = len(def_pg)
    rows = []
    for pos in POS:
        try:
            o_pts = off_pg.loc[oteam, pos]
            o_r = off_rk.loc[oteam, pos]
            d_pts = def_pg.loc[dteam, pos]
            d_r = def_rk.loc[dteam, pos]
        except KeyError:
            continue
        if o_pts != o_pts or d_pts != d_pts:
            continue
        sc = ((n_o - o_r) / (n_o - 1.0) + (n_d - d_r) / (n_d - 1.0)) / 2.0
        if sc >= 0.7:
            verdict = "Strong edge"
        elif sc >= 0.55:
            verdict = "Lean edge"
        elif sc <= 0.3:
            verdict = "Tough"
        elif sc <= 0.45:
            verdict = "Lean tough"
        else:
            verdict = "Neutral"
        rows.append({
            "pos": pos, "o_pts": o_pts, "o_rk": int(o_r),
            "d_pts": d_pts, "d_rk": int(d_r), "score": sc,
            "verdict": verdict, "n_d": n_d,
            "oteam": oteam, "dteam": dteam,
        })
    return rows


def allows_text(rank, n_d):
    if rank == 1:
        return "allows the most"
    if rank == n_d:
        return "allows the fewest"
    return "allows the " + ordn(rank) + " most"


def pos_line(r):
    return (
        r["oteam"] + " " + r["pos"] + " (ranks " + ordn(r["o_rk"])
        + " in points per game) vs " + r["dteam"] + ", which "
        + allows_text(r["d_rk"], r["n_d"]) + " to the position"
    )


def pos_story(rows):
    if not rows:
        return ""
    best = max(rows, key=lambda r: r["score"])
    worst = min(rows, key=lambda r: r["score"])
    txt = "Best spot: " + pos_line(best) + ". "
    if worst is not best:
        txt += "Toughest spot: " + pos_line(worst) + "."
    return txt


def pos_df(rows):
    out = []
    for r in rows:
        out.append({
            "Position": r["pos"],
            "Offense pts/g": round(r["o_pts"], 1),
            "Off rank": r["o_rk"],
            "Defense allows": round(r["d_pts"], 1),
            "Def rank (1=softest)": r["d_rk"],
            "Matchup": r["verdict"],
            "Key players (pts/g)": key_players(r["oteam"], r["pos"]),
        })
    return pd.DataFrame(out)


story_a, gap_a = offense_story(away, home)
story_h, gap_h = offense_story(home, away)
rows_a = pos_rows(away, home)
rows_h = pos_rows(home, away)

st.subheader("Quick read")
if gap_a > gap_h + 3:
    lead = away + "'s offense has the better overall matchup."
elif gap_h > gap_a + 3:
    lead = home + "'s offense has the better overall matchup."
else:
    lead = "The two offenses have similar overall matchups."
st.markdown("- " + lead)
allrows = rows_a + rows_h
for r in sorted(allrows, key=lambda x: -x["score"])[:3]:
    if r["score"] >= 0.55:
        st.markdown("- Favorable: " + pos_line(r))
for r in sorted(allrows, key=lambda x: x["score"])[:2]:
    if r["score"] <= 0.45:
        st.markdown("- Tough: " + pos_line(r))

st.subheader(away + " offense vs " + home + " defense")
st.markdown(story_a)
st.dataframe(
    matchup_table(away, home), use_container_width=True, hide_index=True
)
st.markdown("**Position matchups.** " + pos_story(rows_a))
st.dataframe(pos_df(rows_a), use_container_width=True, hide_index=True)

st.subheader(home + " offense vs " + away + " defense")
st.markdown(story_h)
st.dataframe(
    matchup_table(home, away), use_container_width=True, hide_index=True
)
st.markdown("**Position matchups.** " + pos_story(rows_h))
st.dataframe(pos_df(rows_h), use_container_width=True, hide_index=True)

st.caption(
    "This is a stats-only read. It does not know about injuries, weather, "
    "or recent roster moves, and a few games make for small samples. "
    "Matchup score blends how well the offense produces at a position "
    "with how many points the defense allows to it."
)