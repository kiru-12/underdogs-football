# ⚽ Underdog Football — What Makes Underdogs Win?

> *"The history of football is littered with stories of sides that had no right to win — yet did."*

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Overview

**underdog-football** is a data-science research project that asks a single question:

> **What common qualities allow underdog football teams to dramatically exceed expectations?**

Using nine historical case studies spanning club football and international tournaments, this project collects match statistics and contextual data, engineers 28 features across five analytical dimensions, applies machine learning to find patterns, runs NLP sentiment analysis on media coverage, and surfaces all insights through an interactive Plotly Dash dashboard.

The project's primary deliverable is the **Underdog DNA Score** — a composite 0–100 index that quantifies how strongly any team exhibits the hallmarks of a historically successful underdog. This score, together with five supporting World Cup predictor metrics, can be plugged directly into any external prediction system.

---

## Motivation

Every few years, a team defies the odds in a way that captivates the world. Leicester City at 5000-1. Morocco reaching the last four of a World Cup. Denmark winning a tournament they weren't supposed to enter. These stories feel magical — but is there a repeatable formula underneath them?

This project treats that question as a machine learning problem. By examining the structural, tactical, leadership, cohesion, and contextual attributes of known underdog successes, we identify whether a common "underdog blueprint" exists — and what it looks like in practice.

---

## Case Studies

| Team | Competition | Season | Key Achievement | Pre-Season Odds |
|---|---|---|---|---|
| **Leicester City** | English Premier League | 2015-16 | Won PL title — first in club history | 5000-1 |
| **Morocco** | FIFA World Cup | 2022 | First African/Arab nation in WC semi-final | 150-1 |
| **Bayer Leverkusen** | Bundesliga | 2023-24 | Unbeaten entire season; first title in club history | 25-1 |
| **Greece** | UEFA European Championship | 2004 | Won Euro 2004 as heavy outsiders | 80-1 |
| **FC Porto** | UEFA Champions League | 2003-04 | Won UCL under Mourinho, eliminating Man Utd | — |
| **Denmark** | UEFA European Championship | 1992 | Won Euro 1992 as late replacements for Yugoslavia | — |
| **Iceland** | UEFA European Championship | 2016 | Reached QF (population ~336k); eliminated England | — |
| **South Korea** | FIFA World Cup | 2002 | Reached semi-finals as co-hosts under Hiddink | — |
| **Nottingham Forest** | European Cup | 1977-80 | Back-to-back European Cups from Division 2 | — |

---

## Project Structure

```
underdog-football/
├── data/
│   ├── raw/
│   │   ├── manual_case_studies.csv       ← curated case study inputs
│   │   └── news/                         ← JSON news corpora per team
│   ├── processed/                        ← pipeline outputs (CSV)
│   │   ├── features.csv                  ← 28-feature matrix
│   │   ├── dna_scores.csv                ← Underdog DNA Score per team
│   │   ├── cluster_results.csv           ← cluster assignments
│   │   ├── sentiment_scores.csv          ← NLP sentiment per team
│   │   └── wc_predictor_metrics.csv      ← portable predictor metrics
│   └── models/                           ← saved model artefacts (.joblib)
├── src/
│   ├── scraping/
│   │   ├── fbref_scraper.py              ← FBref stats via soccerdata
│   │   └── transfermarkt_scraper.py      ← squad values & market data
│   ├── features/
│   │   ├── structural.py                 ← squad resources vs. competition
│   │   ├── tactical.py                   ← pressing, xG, style metrics
│   │   ├── leadership.py                 ← manager & captain stability
│   │   ├── cohesion.py                   ← squad chemistry & continuity
│   │   └── contextual.py                 ← odds, ELO, media environment
│   ├── models/
│   │   ├── clustering.py                 ← K-Means / DBSCAN archetypes
│   │   ├── classification.py             ← XGBoost binary classifier
│   │   └── feature_importance.py         ← SHAP explainability
│   ├── nlp/
│   │   └── sentiment.py                  ← HuggingFace DistilBERT pipeline
│   └── dashboard/
│       ├── app.py                        ← Dash entry point
│       └── layouts/
│           ├── overview.py               ← timeline & world map
│           ├── team_deep_dive.py         ← per-team radar + SHAP
│           └── model_insights.py         ← feature importance & clusters
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modelling.ipynb
│   └── 04_nlp.ipynb
├── tests/
├── build_features.py             ← run the full 5-dimension feature pipeline
├── build_manual_case_studies.py  ← (re)generate the curated CSV
├── clustering.py                 ← cluster teams into archetypes
├── dna_score.py                  ← compute Underdog DNA Scores
├── feature_importance.py         ← SHAP feature ranking
├── sentiment_scraper.py          ← NewsAPI + VADER sentiment scoring
├── validate_data.py              ← data quality checks
├── world_cup_predictor_metrics.py← portable metrics for any predictor
├── config.py                     ← central config (paths, features, params)
├── requirements.txt
├── setup.sh
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.11+
- Git Bash or WSL (Windows) for `setup.sh`

### 1. Clone the repository

```bash
git clone https://github.com/your-username/underdog-football.git
cd underdog-football
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# Linux / macOS / Git Bash
source venv/bin/activate
# Windows (Command Prompt)
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the scaffold script (first time only)

```bash
bash setup.sh
```

### 5. Verify config

```bash
python config.py
```

---

## Running the Full Pipeline

Run these scripts in order from the project root. Each step saves its output to `data/processed/`.

```bash
# 1. Build the manual case study CSV
python build_manual_case_studies.py

# 2. Engineer all 28 features (structural, tactical, cohesion, leadership, contextual)
python build_features.py

# 3. Score each team on the Underdog DNA index
python dna_score.py

# 4. Cluster teams into underdog archetypes
python clustering.py

# 5. Compute SHAP feature importances
python feature_importance.py

# 6. Score NLP sentiment from news corpora
python sentiment_scraper.py

# 7. Generate World Cup predictor metrics
python world_cup_predictor_metrics.py

# 8. Validate all processed data
python validate_data.py
```

Then launch the dashboard:

```bash
python src/dashboard/app.py
# Open http://localhost:8050
```

---

## Methodology

### Phase 1 — Data Collection

- **`fbref_scraper.py`** uses the `soccerdata` library to collect per-team seasonal statistics: xG, xGA, possession, pressing intensity (PPDA), squad age, and match results.
- **`transfermarkt_scraper.py`** collects squad market valuations, player nationalities, wage estimates, and managerial tenure data.
- **News corpus**: JSON corpora under `data/raw/news/` are scored with VADER sentiment and a HuggingFace DistilBERT pipeline.

### Phase 2 — Feature Engineering (5 Dimensions, 28 Features)

Each team-season is represented as a normalised feature vector across five analytical dimensions. All feature modules degrade gracefully — a missing input column produces NaN with a logged warning rather than raising an exception.

| Dimension | Features | Source columns |
|---|---|---|
| **Structural** | `squad_value_vs_league_avg`, `wage_bill_percentile`, `squad_depth_score`, `youth_ratio`, `foreign_player_ratio` | `squad_market_value_eur`, `wage_bill_rank` |
| **Tactical** | `xg_overperformance`, `xga_underperformance`, `shot_efficiency`, `defensive_solidity`, `press_intensity_score`, `set_piece_reliance` | FBref xG/xGA/shot data |
| **Cohesion** | `core_retention_score`, `manager_stability_score`, `key_player_dependency`, `tactical_flexibility`, `squad_nationality_diversity` | Transfermarkt squad data |
| **Leadership** | `manager_tenure_days`, `manager_previous_title_count`, `captain_age`, `captain_intl_caps`, `coaching_staff_continuity_score`, `manager_win_rate_prior_season` | `manager_tenure_months` (CSV) |
| **Contextual** | `pre_tournament_elo`, `pre_season_bookmaker_odds`, `media_article_volume_pre`, `sentiment_score_pre`, `group_strength_avg_elo`, `fixture_difficulty_index` | `pre_season_odds` (CSV), NewsAPI |

### Phase 3 — Machine Learning

- **Clustering (K-Means / DBSCAN + UMAP)**: discovers underdog archetypes (e.g. "defensive block", "high-press collective", "experienced underdog"). Results in `data/processed/cluster_results.csv`.
- **Classification (XGBoost)**: binary classifier (underdog success = 1, baseline = 0) evaluated with Stratified K-Fold cross-validation; PR-AUC is the primary metric given class imbalance.
- **SHAP explainability**: per-team and global feature attributions identifying which dimensions most consistently predict underdog success.

### Phase 4 — NLP Sentiment Analysis

A DistilBERT sentiment pipeline scores media tone (−1 to +1) before, during, and after each campaign, producing a "belief momentum" curve per team in `data/processed/sentiment_scores.csv`.

### Phase 5 — Dashboard

An interactive Plotly Dash dashboard at `http://localhost:8050`:
- **Overview tab**: world map and timeline of all nine case studies
- **Team deep-dive tab**: 6-dimension radar chart (DNA components) + SHAP waterfall
- **Model insights tab**: global feature importance bar chart, UMAP cluster scatter, sentiment timeline

---

## Tangible Metrics & How to Use Them

### 1. Underdog DNA Score (`dna_scores.csv`)

A single **0–100 composite index** that quantifies how strongly a team exhibits the hallmarks of a historically successful underdog. Higher = more underdog-like.

**Components and weights:**

| Component | Weight | Primary feature |
|---|---|---|
| `cohesion_retention_score` | 20% | `core_retention_score` |
| `leadership_quality_score` | 20% | `manager_stability_score` |
| `tactical_clarity_score` | 18% | `press_intensity_score` |
| `contextual_opportunity_score` | 17% | `pre_season_odds` (higher odds = more underdog) |
| `clinical_efficiency_score` | 15% | `shot_efficiency` |
| `motivation_culture_score` | 10% | `key_player_dependency` |

**Interpretation:**

| Score range | Meaning |
|---|---|
| 70–100 | Strong underdog DNA — historical profile matches Leicester / Morocco / Greece |
| 50–69 | Moderate underdog characteristics — potential upset candidate |
| < 50 | Favourite-tier profile — fewer underdog signals |

**Usage in code:**

```python
from dna_score import calculate_dna_score
import pandas as pd

features = pd.read_csv("data/processed/features.csv")
scored = calculate_dna_score(features)
print(scored[["team", "season", "underdog_dna_score", "dna_rank"]])
```

---

### 2. World Cup Predictor Metrics (`wc_predictor_metrics.csv`)

Five portable metrics designed to be dropped into any external tournament prediction model. All are normalised 0–1 (except `upset_potential_index`, which is 0–100).

| Metric | Abbreviation | What it measures |
|---|---|---|
| `upset_potential_index` | UPI | Overall composite underdog score (mirrors DNA Score) |
| `resource_gap_ratio` | RGR | How much weaker the team is financially vs. average opponent |
| `leadership_stability_score` | LSS | Manager tenure + whether a historic first is being chased |
| `cohesion_pressure_score` | CPS | Squad continuity + defensive identity under pressure |
| `motivational_momentum_score` | MMS | Narrative intensity (underdogs, co-hosts, late replacements) |

**Integrating into a match/tournament prediction model:**

```python
from world_cup_predictor_metrics import compute_metrics

# Blend with your existing Elo-based win probability
new_win_prob = base_elo_prob * 0.65 + (upset_potential_index / 100) * 0.35

# Or as a multiplicative upset adjustment
adjusted_prob = base_prob * (1 + 0.5 * (upset_potential_index - 50) / 100)
```

**Threshold guide:**

| UPI | Recommended action |
|---|---|
| > 70 | Strong underdog candidate — consider bumping win probability upwards |
| 50–70 | Moderate underdog — slight positive adjustment |
| < 50 | Favourite-tier — no adjustment or small negative adjustment |

**Usage in code:**

```python
from world_cup_predictor_metrics import compute_metrics
import pandas as pd

teams = pd.DataFrame({
    "team": ["Morocco", "England"],
    "squad_market_value_eur": [285_000_000, 950_000_000],
    "avg_group_opponent_value_eur": [600_000_000, 500_000_000],
    "pre_tournament_odds": [150.0, 9.0],
    "manager_tenure_months": [3, 18],
    "historic_first_time": [True, False],
    "core_retention_score": [88.0, 72.0],
    "manager_stability_score": [0.4, 0.7],
    "rival_top_team_underperformed": [False, False],
})
result = compute_metrics(teams)
print(result[["team", "upset_potential_index", "resource_gap_ratio",
              "leadership_stability_score", "cohesion_pressure_score",
              "motivational_momentum_score"]])
```

---

### 3. Feature Importance (SHAP)

`feature_importance.py` produces SHAP values for every team-feature combination. Key outputs:

- **Global bar chart**: which features most distinguish underdog successes from typical finishes across all case studies
- **Per-team waterfall**: which specific features pushed a given team's classification score up or down

Run:

```bash
python feature_importance.py
# Saves plots to outputs/plots/ and prints a ranked feature table
```

Evidence from the nine case studies consistently ranks these features highest:

1. `manager_stability_score` — long-serving managers in all nine cases
2. `squad_value_vs_league_avg` — all nine teams outperformed their resource level
3. `core_retention_score` — stable squads over multiple seasons
4. `pre_season_bookmaker_odds` — genuine outsider status
5. `press_intensity_score` / `defensive_solidity` — tactical identity

---

### 4. Cluster Archetypes (`cluster_results.csv`)

K-Means clustering (k=3, validated by elbow and silhouette analysis) groups the nine case studies into three repeatable underdog archetypes:

| Archetype | Typical profile | Example teams |
|---|---|---|
| **Defensive Block** | Low squad value, deep shape, set-piece reliant, long-serving manager | Greece 2004, Morocco 2022 |
| **High-Press Collective** | Moderate resources, intense press, xG over-performance, cohesive XI | Leicester 2015-16, Bayer Leverkusen 2023-24 |
| **Experienced Underdog** | Veteran squad, tactical flexibility, strong leadership, narrative momentum | Denmark 1992, Nottingham Forest 1977-80 |

Use cluster assignments to contextualise a new team's underdog profile beyond a single score.

---

### 5. Sentiment Timeline (`sentiment_scores.csv`)

VADER + DistilBERT scores per team per time window (pre / during / post campaign), ranging from −1 (negative) to +1 (positive).

Practically useful for:
- Detecting "belief flip" moments (when media sentiment shifted from sceptical to supportive)
- Correlating media narrative with on-pitch momentum in tournament rounds
- Generating a "media tail-wind" feature for future prediction work

> **Note:** Free-tier NewsAPI coverage is limited to the last 30 days. Sentiment data is fully populated for Bayer Leverkusen 2023-24 and Morocco 2022. Historical cases (pre-2020) fall back to the pre-loaded JSON corpora in `data/raw/news/`, which are scored via VADER.

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data | `pandas`, `numpy`, `soccerdata`, `requests`, `beautifulsoup4` |
| Machine Learning | `scikit-learn`, `xgboost`, `shap`, `umap-learn` |
| NLP | `transformers` (HuggingFace), `torch`, `spacy`, `nltk` |
| Visualisation | `plotly`, `dash`, `dash-bootstrap-components`, `seaborn` |
| Utilities | `joblib`, `python-dotenv`, `tqdm` |

---

## Data Sources

| Source | Data | Access |
|---|---|---|
| [FBref](https://fbref.com) | Match stats, xG, possession, pressing | `soccerdata` library / scraping |
| [Transfermarkt](https://www.transfermarkt.com) | Squad values, manager tenure, nationalities | Web scraping |
| [Club Elo](http://clubelo.com) | Historical ELO ratings | API / CSV download |
| [NewsAPI](https://newsapi.org) | News headlines for sentiment (free tier: last 30 days) | API key in `.env` |
| [Odds Portal](https://www.oddsportal.com) | Historical bookmaker odds | Web scraping |

---

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

---

## License

[MIT](LICENSE)

---

## Credits

Built as a football analytics research project exploring the intersection of sports science, machine learning, and narrative analysis.

*"It's not about the size of the dog in the fight — it's about the size of the fight in the dog."*
