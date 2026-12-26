"""Verify SQLite vs CSV key parity and full season continuity."""
import sqlite3
from pathlib import Path
import pandas as pd

raw = Path(__file__).resolve().parents[1] / "data" / "raw"
con = sqlite3.connect(raw / "nba.sqlite")

for tbl, key in [
    ("common_player_info", "person_id"),
    ("draft_combine_stats", "player_id"),
    ("draft_history", "person_id"),
    ("player", "id"),
    ("team_details", "team_id"),
    ("team_history", "team_id"),
]:
    s = set(pd.read_sql(f'SELECT "{key}" FROM "{tbl}"', con)[key].astype(str))
    c = set(pd.read_csv(raw / "csv" / f"{tbl}.csv", usecols=[key])[key].astype(str))
    print(f"{tbl:22s}: sqlite={len(s):5d}, csv={len(c):5d}, only_sqlite={len(s - c):4d}, only_csv={len(c - s):4d}, overlap={len(s & c):5d}")
con.close()

g = pd.read_csv(raw / "csv" / "game.csv", usecols=["season_id", "season_type", "game_id", "game_date", "team_id_home", "team_id_away"]).drop_duplicates("game_id")
g["yr"] = g["season_id"].astype(str).str[-4:].astype(int)
piv = g.groupby(["yr", "season_type"]).size().unstack(fill_value=0)
print("\nSeasons since 1980 with < 1100 Regular Season games:")
print(piv[(piv.index >= 1980) & (piv.get("Regular Season", 0) < 1100)].to_string())

teams = set(pd.read_csv(raw / "csv" / "team.csv", usecols=["id"])["id"])
rs_po = g[g["season_type"].isin(["Regular Season", "Playoffs"])]
rs_po_2000 = rs_po[rs_po["yr"] >= 2000]
print("\nDistinct home teams in RS+PO (all time):", rs_po["team_id_home"].nunique(), "| since 2000:", rs_po_2000["team_id_home"].nunique())
print("2000+ RS+PO teams not in team.csv:", set(rs_po_2000["team_id_home"]) - teams)
print("All-time RS+PO teams not in team.csv:", len(set(rs_po["team_id_home"]) - teams))
