"""
NFL Matchup Stats App (Streamlit)

Run locally:  pip install streamlit nflreadpy pandas
              streamlit run app.py
"""

import nflreadpy as nfl
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NFL Matchup Stats", page_icon="🏈", layout="wide")
st.title("🏈 NFL Matchup Stats")

POSITIONS = ["QB", "RB", "WR", "TE"]
STAT_COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds",
           "passing_interceptions", "carries", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "rushing_tds",
           "targets", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds",
           "carries", "rushing_yards"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
}

# ---------------- Sidebar settings ----------------
all_seasons = list(range(2025, 2017, -1))
seasons = st.sidebar.multiselect("Seasons", all_seasons, default=[2025, 2024, 2023])
scoring = st.sidebar.radio("Scoring", ["fantasy_points_ppr", "fantasy_points"],
                           format_func=lambda s: "PPR" if s.endswith("ppr") else "Standard")
if not seasons:
    st.warning("Pick at least one season in the sidebar.")
    st.stop()


# ---------------- Data loading (cached) ----------------
@st.cache_data(show_spinner="Loading player stats...")
def load_stats(seasons):
    df = nfl.load_player_stats(list(seasons)).to_pandas()
    return df[(df["season_type"] == "REG") & df["opponent_team"].notna()].copy()


@st.cache_data(show_spinner="Loading play-by-play (first load is slow)...
