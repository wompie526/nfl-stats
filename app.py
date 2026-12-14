import nflreadpy as nfl
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NFL Matchup Stats", layout="wide")
st.title("NFL Matchup Stats")

POSITIONS = ["QB", "RB", "WR", "TE"]

QB_COLS = [
    "completions", "attempts", "passing_yards", "passing_tds",
    "passing_interceptions", "carries", "rushing_yards", "rushing_tds",
]
RB_COLS = [
    "carries", "rushing_yards", "rushing_tds", "targets",
    "receptions", "receiving_yards", "receiving_tds",
]
WR_COLS = [
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "carries", "rushing_yards",
]
TE_COLS = ["targets", "receptions", "receiving_yards", "receiving_tds"]
STAT_COLS = {"QB": QB_COLS, "RB": RB_COLS, "WR": WR_COLS, "TE": TE_COLS}

all_seasons = list(range(2025, 2017, -1))
seasons = st.sidebar.multiselect(
    "Seasons", all_seasons, default=[2025, 2024, 2023]
)
scoring = st.sidebar.radio(
    "Scoring",
    ["fantasy_points_ppr", "fantasy_points"],
    format_func=lambda s: "PPR" if s.endswith("ppr") else "Standard",
)
if not seasons:
    st.warning("Pick at least one season in the sidebar.")
    st.stop()


@st.cache_data
def load_stats(seasons):
    df = nfl.load_player_stats(list(seasons)).to_pandas()
    df = df[df["season_type"] == "REG"]
    return df[df["opponent_team"].notna()].copy()


@st.cache_data
def load_team_summary(seasons):
    pbp = nfl.load_pbp(list(seasons)).to_pandas()
    pbp = pbp[pbp["season_type"] == "REG"]
    pbp = pbp[pbp["play_type"].isin(["pass", "run"])]
    pbp = pbp[pbp["epa"].notna()]
    pbp = pbp[pbp["posteam"].notna()]
    pbp = pbp[pbp["defteam"].notna()].copy()
    pbp["turnover"] = pbp["interception"].fillna(0)
    pbp["turnover"] += pbp["fumble_lost"].fillna(0)
    pbp["explosive"] = (pbp["yards_gained"] >= 20).astype(int)
    is_pass = pbp["play_type"] == "pass"
    is_run = pbp["play_type"] == "run"

    def summarize(col):
        g = pbp.groupby(col)
        out = pd.DataFrame({
            "EPA/play": g["epa"].mean(),
            "Success rate": g["success"].mean(),
            "Yds/play": g["yards_gained"].mean(),
            "Explosive rate": g["explosive"].mean(),
            "Turnover rate": g["turnover"].mean(),
        })
        out["Pass EPA"] = pbp[is_pass].groupby(col)["epa"].mean()
        out["Rush EPA"] = pbp[is_run].groupby(col)["epa"].mean()
        out["Sack rate"] = pbp[is_pass].groupby(col)["sack"].mean()
        return out

    return summarize("posteam"), summarize("defteam")


stats = load_stats(tuple(seasons))
if "player_display_name" in stats.columns:
    NAME = "player_display_name"
else:
    NAME = "player_name"
teams = sorted(stats["opponent_team"].unique())

tab1, tab2, tab3 = st.tabs(
    ["Player vs Defense", "Defense vs Position", "Team Matchup"]
)

with tab1:
    players = stats[stats["position"].isin(POSITIONS)]
    recent = players.sort_values(["season", "week"], ascending=False)
    names = recent[NAME].drop_duplicates().tolist()
    c1, c2 = st.columns(2)
    player = c1.selectbox("Player", names)
    opp = c2.selectbox("Opponent defense", ["All"] + teams)

    p = players[players[NAME] == player]
    pos = p["position"].mode()[0]
    cols = [c for c in STAT_COLS[pos] if c in p.columns]
    cols = cols + [scoring]

    if opp == "All":
        splits = p.groupby("opponent_team")[cols].mean()
        splits["games"] = p.groupby("opponent_team").size()
        splits = splits.sort_values(scoring, ascending=False)
        st.subheader(player + " (" + pos + ") by opponent")
        st.dataframe(splits.round(1), use_container_width=True)
    else:
        vs = p[p["opponent_team"] == opp]
        vs = vs.sort_values(["season", "week"])
        if vs.empty:
            st.info("No games vs " + opp + " in these seasons.")
        else:
            st.subheader(player + " (" + pos + ") vs " + opp)
            avg_vs = vs[scoring].mean()
            avg_all = p[scoring].mean()
            m1, m2, m3 = st.columns(3)
            m1.metric("Games", len(vs))
            m2.metric(
                "Avg pts vs " + opp,
                round(avg_vs, 1),
                round(avg_vs - avg_all, 1),
            )
            m3.metric("Overall avg", round(avg_all, 1))

            summary = pd.DataFrame({
                "vs " + opp: vs[cols].mean(),
                "overall": p[cols].mean(),
            })
            summary["diff"] = summary.iloc[:, 0] - summary.iloc[:, 1]
            st.dataframe(summary.round(1), use_container_width=True)
            st.caption("Game log")
            log_cols = ["season", "week", "team"] + cols
            st.dataframe(
                vs[log_cols], use_container_width=True, hide_index=True
            )

            latest = stats["season"].max()
            d = stats[stats["season"] == latest]
            d = d[d["position"] == pos]
            by_game = d.groupby(["week", "opponent_team"])[scoring].sum()
            allowed = by_game.groupby("opponent_team").mean()
            rank = allowed.rank(ascending=False, method="min")
            if opp in allowed.index:
                st.info(
                    opp + " vs " + pos + " in " + str(latest) + ": "
                    + str(round(allowed[opp], 1)) + " pts allowed/game, "
                    + "rank " + str(int(rank[opp])) + " of "
                    + str(len(rank)) + " (1 = softest)"
                )

with tab2:
    st.subheader("Fantasy points allowed per game")
    pos_sel = st.multiselect("Positions", POSITIONS, default=POSITIONS)
    d = stats[stats["position"].isin(pos_sel)]
    keys = ["season", "week", "opponent_team", "position"]
    per_game = d.groupby(keys, as_index=False)[scoring].sum()
    allowed = per_game.groupby(["opponent_team", "position"])[scoring]
    allowed = allowed.mean().unstack()
    allowed["TOTAL"] = allowed.sum(axis=1)
    allowed = allowed.sort_values("TOTAL", ascending=False)
    st.dataframe(allowed.round(1), use_container_width=True)

    st.subheader("Top performances against one defense")
    dsel = st.selectbox("Defense", teams, key="dsel")
    top = stats[stats["opponent_team"] == dsel]
    top = top[top["position"].isin(POSITIONS)]
    top = top.sort_values(scoring, ascending=False).head(15)
    top_cols = [NAME, "position", "team", "season", "week", scoring]
    st.dataframe(
        top[top_cols], use_container_width=True, hide_index=True
    )

with tab3:
    st.subheader("Team offense vs team defense")
    st.caption("Rank 1 = best in the league.")
    off, dfn = load_team_summary(tuple(seasons))
    flip = ["Sack rate", "Turnover rate"]

    c1, c2 = st.columns(2)
    off_team = c1.selectbox("Offense", sorted(off.index), key="off")
    def_team = c2.selectbox("Defense", sorted(dfn.index), key="def")

    rows = []
    for m in off.columns:
        o_rank = off[m].rank(ascending=(m in flip), method="min")
        d_rank = dfn[m].rank(ascending=(m not in flip), method="min")
        o = int(o_rank[off_team])
        d = int(d_rank[def_team])
        if o < d:
            edge = "Offense"
        elif o > d:
            edge = "Defense"
        else:
            edge = "Even"
        rows.append({
            "Stat": m,
            "Offense": round(off.loc[off_team, m], 3),
            "Off rank": o,
            "Defense": round(dfn.loc[def_team, m], 3),
            "Def rank": d,
            "Edge": edge,
        })
    st.dataframe(
        pd.DataFrame(rows), use_container_width=True, hide_index=True
    )
