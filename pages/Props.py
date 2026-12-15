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
    return re.sub(r"\