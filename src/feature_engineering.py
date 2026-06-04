import pandas as pd
import numpy as np
from config import DATA_RAW, DATA_PROC, FORM_WINDOW, ELO_K

# ─────────────────────────────────────────────
# 1. LOAD & CLEAN RAW RESULTS
# ─────────────────────────────────────────────
def load_matches():
    df = pd.read_csv(DATA_RAW / "results.csv", parse_dates=["date"])
    df = df[df["date"].dt.year >= 2000].copy()   # recent data is more predictive
    df = df.sort_values("date").reset_index(drop=True)

    # Tournament weight
    wt = {
        "FIFA World Cup": 1.0,
        "FIFA World Cup qualification": 0.85,
        "UEFA Euro": 0.9,
        "Copa América": 0.9,
        "Friendly": 0.5,
    }
    df["tournament_weight"] = df["tournament"].map(wt).fillna(0.7)

    # Target variable: 2=home win, 1=draw, 0=home loss
    df["result"] = np.where(df["home_score"] > df["away_score"], 2,
                   np.where(df["home_score"] == df["away_score"], 1, 0))
    return df

# ─────────────────────────────────────────────
# 2. ELO RATINGS (computed match by match)
# ─────────────────────────────────────────────
def expected(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))

def update_elo(ratings: dict, home: str, away: str, result: int, weight: float):
    ra = ratings.get(home, 1500)
    rb = ratings.get(away, 1500)
    score = result / 2           # 2→1.0, 1→0.5, 0→0.0
    ea = expected(ra, rb)
    k = ELO_K * weight
    ratings[home] = ra + k * (score - ea)
    ratings[away] = rb + k * ((1 - score) - (1 - ea))
    return ratings

def compute_elo_history(df):
    ratings = {}
    home_elos, away_elos = [], []
    for _, row in df.iterrows():
        home_elos.append(ratings.get(row.home_team, 1500))
        away_elos.append(ratings.get(row.away_team, 1500))
        ratings = update_elo(ratings, row.home_team, row.away_team,
                             row.result, row.tournament_weight)
    df["home_elo"] = home_elos
    df["away_elo"] = away_elos
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    return df, ratings  # ratings = latest ELO per team

# ─────────────────────────────────────────────
# 3. ROLLING FORM FEATURES (per team per match)
# ─────────────────────────────────────────────
def rolling_team_stats(df, team_col, goals_for_col, goals_against_col, window=FORM_WINDOW):
    """Build rolling stats for one side (home or away)."""
    stats = {}   # {team: list of past matches}
    win_rates, gf_avgs, ga_avgs, gd_avgs = [], [], [], []

    for _, row in df.iterrows():
        team  = row[team_col]
        gf    = row[goals_for_col]
        ga    = row[goals_against_col]
        res   = 1 if row["result"] == (2 if team_col == "home_team" else 0) else 0

        hist  = stats.get(team, [])
        recent = hist[-window:]
        win_rates.append(np.mean([r["win"]  for r in recent]) if recent else 0.5)
        gf_avgs.append  (np.mean([r["gf"]   for r in recent]) if recent else 1.2)
        ga_avgs.append  (np.mean([r["ga"]   for r in recent]) if recent else 1.2)
        gd_avgs.append  (np.mean([r["gf"]-r["ga"] for r in recent]) if recent else 0)

        hist.append({"win": res, "gf": gf, "ga": ga})
        stats[team] = hist

    return win_rates, gf_avgs, ga_avgs, gd_avgs

def add_form_features(df):
    hw, hgf, hga, hgd = rolling_team_stats(df, "home_team", "home_score", "away_score")
    aw, agf, aga, agd = rolling_team_stats(df, "away_team", "away_score", "home_score")
    df["home_win_rate"]     = hw;   df["away_win_rate"]     = aw
    df["home_avg_gf"]       = hgf;  df["away_avg_gf"]       = agf
    df["home_avg_ga"]       = hga;  df["away_avg_ga"]       = aga
    df["home_avg_gd"]       = hgd;  df["away_avg_gd"]       = agd
    df["win_rate_diff"]     = df["home_win_rate"] - df["away_win_rate"]
    df["avg_gd_diff"]       = df["home_avg_gd"]  - df["away_avg_gd"]
    return df

# ─────────────────────────────────────────────
# 4. HEAD-TO-HEAD FEATURES
# ─────────────────────────────────────────────
def add_h2h_features(df, n=5):
    h2h_win, h2h_gd = [], []
    history = {}   # {(home, away): [...]}

    for _, row in df.iterrows():
        key  = (row.home_team, row.away_team)
        rkey = (row.away_team, row.home_team)
        past = history.get(key, []) + [
            {"win": r["loss"], "gd": -r["gd"]}
            for r in history.get(rkey, [])
        ]
        recent = sorted(past, key=lambda x: x.get("date", 0))[-n:]

        h2h_win.append(np.mean([r["win"] for r in recent]) if recent else 0.5)
        h2h_gd.append (np.mean([r["gd"]  for r in recent]) if recent else 0)

        history.setdefault(key, []).append({
            "win":  int(row.result == 2),
            "loss": int(row.result == 0),
            "gd":   row.home_score - row.away_score,
            "date": row.date
        })

    df["h2h_home_win_rate"] = h2h_win
    df["h2h_goal_diff"]     = h2h_gd
    return df

# ─────────────────────────────────────────────
# 5. FINAL FEATURE MATRIX
# ─────────────────────────────────────────────
FEATURES = [
    "elo_diff",
    "home_win_rate", "away_win_rate", "win_rate_diff",
    "home_avg_gf",   "away_avg_gf",
    "home_avg_ga",   "away_avg_ga",
    "home_avg_gd",   "away_avg_gd",   "avg_gd_diff",
    "h2h_home_win_rate", "h2h_goal_diff",
    "tournament_weight",
    "neutral",
]

def build_features(save=True):
    df = load_matches()
    df, latest_elo = compute_elo_history(df)
    df = add_form_features(df)
    df = add_h2h_features(df)

    df["neutral"] = df["neutral"].astype(int)

    X = df[FEATURES]
    y = df["result"]

    if save:
        df.to_csv(DATA_PROC / "matches_clean.csv", index=False)
        X.to_csv(DATA_PROC / "features_train.csv", index=False)
        y.to_csv(DATA_PROC / "target_train.csv",   index=False)
        print(f"Saved {len(X)} training rows, {len(FEATURES)} features")

    return X, y, latest_elo

if __name__ == "__main__":
    X, y, elo = build_features()
    print(X.describe())
