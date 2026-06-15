import nbformat as nbf
nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("### Cell 1 — Imports"),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.3f}'.format)"""),
    
    nbf.v4.new_markdown_cell("### Cell 2 — Load your data"),
    nbf.v4.new_code_cell("""df = pd.read_csv('../data/raw/results.csv', parse_dates=['date'])

print("Shape:", df.shape)
print("\\nColumns:", df.columns.tolist())
print("\\nDate range:", df['date'].min(), "→", df['date'].max())
df.head()"""),
    
    nbf.v4.new_markdown_cell("### Cell 3 — Filter to 2000 onwards & add target variable"),
    nbf.v4.new_code_cell("""df = df[df['date'].dt.year >= 2000].copy()
df = df.sort_values('date').reset_index(drop=True)

# Target: 2 = home win, 1 = draw, 0 = home loss
df['result'] = np.where(df['home_score'] > df['away_score'], 2,
               np.where(df['home_score'] == df['away_score'], 1, 0))

# Tournament weight
tournament_weights = {
    'FIFA World Cup': 1.0,
    'FIFA World Cup qualification': 0.85,
    'UEFA Euro': 0.9,
    'Copa América': 0.9,
    'African Cup of Nations': 0.85,
    'Friendly': 0.5,
}
df['tournament_weight'] = df['tournament'].map(tournament_weights).fillna(0.7)

print("Matches after 2000:", len(df))
print("\\nResult distribution:")
print(df['result'].value_counts().rename({2:'Home win', 1:'Draw', 0:'Away win'}))"""),

    nbf.v4.new_markdown_cell("### Cell 4 — ELO ratings (computed match by match)"),
    nbf.v4.new_code_cell("""ELO_K = 32

def expected_score(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))

def update_elo(ratings, home, away, result, weight):
    ra = ratings.get(home, 1500)
    rb = ratings.get(away, 1500)
    score = result / 2   # 2→1.0, 1→0.5, 0→0.0
    ea = expected_score(ra, rb)
    k = ELO_K * weight
    ratings[home] = ra + k * (score - ea)
    ratings[away] = rb + k * ((1 - score) - (1 - ea))
    return ratings

ratings = {}
home_elos, away_elos = [] , []

for _, row in df.iterrows():
    home_elos.append(ratings.get(row['home_team'], 1500))
    away_elos.append(ratings.get(row['away_team'], 1500))
    ratings = update_elo(ratings, row['home_team'], row['away_team'],
                         row['result'], row['tournament_weight'])

df['home_elo'] = home_elos
df['away_elo'] = away_elos
df['elo_diff'] = df['home_elo'] - df['away_elo']

print("ELO computed for", len(ratings), "teams")
print("\\nTop 10 teams by current ELO:")
top_elo = sorted(ratings.items(), key=lambda x: -x[1])[:10]
for rank, (team, elo) in enumerate(top_elo, 1):
    print(f"  {rank}. {team}: {elo:.0f}")"""),
    
    nbf.v4.new_markdown_cell("### Cell 5 — Rolling form features (last 10 matches per team)"),
    nbf.v4.new_code_cell("""FORM_WINDOW = 10

def compute_rolling_form(df, team_col, gf_col, ga_col, window=FORM_WINDOW):
    team_history = {}
    win_rates, gf_avgs, ga_avgs, gd_avgs = [], [], [], []

    for _, row in df.iterrows():
        team = row[team_col]
        gf   = row[gf_col]
        ga   = row[ga_col]
        is_home = (team_col == 'home_team')
        won  = int(row['result'] == (2 if is_home else 0))

        hist   = team_history.get(team, [])
        recent = hist[-window:]

        win_rates.append(np.mean([r['win'] for r in recent]) if recent else 0.5)
        gf_avgs.append  (np.mean([r['gf']  for r in recent]) if recent else 1.2)
        ga_avgs.append  (np.mean([r['ga']  for r in recent]) if recent else 1.2)
        gd_avgs.append  (np.mean([r['gf'] - r['ga'] for r in recent]) if recent else 0.0)

        hist.append({'win': won, 'gf': gf, 'ga': ga})
        team_history[team] = hist

    return win_rates, gf_avgs, ga_avgs, gd_avgs

hw, hgf, hga, hgd = compute_rolling_form(df, 'home_team', 'home_score', 'away_score')
aw, agf, aga, agd = compute_rolling_form(df, 'away_team', 'away_score', 'home_score')

df['home_win_rate'] = hw;  df['away_win_rate'] = aw
df['home_avg_gf']   = hgf; df['away_avg_gf']   = agf
df['home_avg_ga']   = hga; df['away_avg_ga']   = aga
df['home_avg_gd']   = hgd; df['away_avg_gd']   = agd
df['win_rate_diff'] = df['home_win_rate'] - df['away_win_rate']
df['avg_gd_diff']   = df['home_avg_gd']  - df['away_avg_gd']

print("Form features added ✓")
df[['home_team','away_team','home_win_rate','away_win_rate','home_avg_gf','away_avg_gf']].tail(10)"""),

    nbf.v4.new_markdown_cell("### Cell 6 — Head-to-head features"),
    nbf.v4.new_code_cell("""def compute_h2h(df, n=5):
    h2h_win_rates, h2h_gds = [], []
    history = {}

    for _, row in df.iterrows():
        home, away = row['home_team'], row['away_team']
        key  = (home, away)
        rkey = (away, home)

        past = []
        for r in history.get(key, []):
            past.append({'win': r['win'], 'gd': r['gd'], 'date': r['date']})
        for r in history.get(rkey, []):
            past.append({'win': 1 - r['win'], 'gd': -r['gd'], 'date': r['date']})

        past = sorted(past, key=lambda x: x['date'])[-n:]
        h2h_win_rates.append(np.mean([r['win'] for r in past]) if past else 0.5)
        h2h_gds.append      (np.mean([r['gd']  for r in past]) if past else 0.0)

        history.setdefault(key, []).append({
            'win':  int(row['result'] == 2),
            'gd':   row['home_score'] - row['away_score'],
            'date': row['date']
        })

    return h2h_win_rates, h2h_gds

h2h_wr, h2h_gd = compute_h2h(df)
df['h2h_home_win_rate'] = h2h_wr
df['h2h_goal_diff']     = h2h_gd

print("H2H features added ✓")
df[['home_team','away_team','h2h_home_win_rate','h2h_goal_diff']].tail(10)"""),

    nbf.v4.new_markdown_cell("### Cell 7 — Final feature matrix"),
    nbf.v4.new_code_cell("""df['neutral'] = df['neutral'].astype(int)

FEATURES = [
    'elo_diff',
    'home_win_rate', 'away_win_rate', 'win_rate_diff',
    'home_avg_gf',   'away_avg_gf',
    'home_avg_ga',   'away_avg_ga',
    'home_avg_gd',   'away_avg_gd',   'avg_gd_diff',
    'h2h_home_win_rate', 'h2h_goal_diff',
    'tournament_weight',
    'neutral',
]

X = df[FEATURES]
y = df['result']

print(f"Feature matrix: {X.shape}")
print(f"\\nMissing values:\\n{X.isnull().sum()}")
X.describe()"""),
    
    nbf.v4.new_markdown_cell("### Cell 8 — Correlation & ELO visualization"),
    nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(16, 6))

corr = X.copy()
corr['result'] = y
sns.heatmap(corr.corr()[['result']].sort_values('result', ascending=False),
            annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, ax=axes[0])
axes[0].set_title('Feature correlation with result')

colors = {0: '#E24B4A', 1: '#888780', 2: '#639922'}
labels = {0: 'Away win', 1: 'Draw', 2: 'Home win'}
for res in [0, 1, 2]:
    axes[1].hist(df[df['result']==res]['elo_diff'],
                 bins=40, alpha=0.6,
                 color=colors[res], label=labels[res])
axes[1].set_xlabel('ELO difference (home - away)')
axes[1].set_ylabel('Count')
axes[1].set_title('ELO difference by match outcome')
axes[1].legend()

plt.tight_layout()
plt.show()"""),

    nbf.v4.new_markdown_cell("### Cell 9 — Save processed data"),
    nbf.v4.new_code_cell("""df.to_csv('../data/processed/matches_clean.csv', index=False)
X.to_csv('../data/processed/features_train.csv', index=False)
y.to_csv('../data/processed/target_train.csv',   index=False)

print("Saved:")
print("  data/processed/matches_clean.csv  →", len(df), "rows")
print("  data/processed/features_train.csv →", X.shape)
print("  data/processed/target_train.csv   →", y.shape)""")
]

nb.cells = cells
with open(r'c:\Users\pc\Desktop\Dev\MLE\fifa2026_predictor\notebooks\02_feature_engineering.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
