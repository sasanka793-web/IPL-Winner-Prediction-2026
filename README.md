# 🏏 IPL 2026 Winner Prediction

A complete machine learning pipeline to predict IPL 2026 outcomes using real ball-by-ball IPL data (2008-2025, 1100+ matches, 278K+ deliveries).

The project supports two prediction modes:
- **Tournament winner probabilities** (all 10 teams)
- **Match-by-match fixture predictions** for the full 2026 schedule

---

## 🏆 Latest Prediction Snapshot

### Tournament Winner Ranking (2026)

| Rank | Team | Win Probability |
|------|------|-----------------|
| 1 | 🔴 Royal Challengers Bengaluru | **11.26%** |
| 2 | 🔵 Rajasthan Royals | 10.68% |
| 3 | 🟣 Kolkata Knight Riders | 10.64% |
| 4 | 🔵 Delhi Capitals | 10.51% |
| 5 | 🟡 Chennai Super Kings | 10.43% |
| 6 | 🔵 Mumbai Indians | 9.76% |
| 7 | 🟢 Lucknow Super Giants | 9.62% |
| 8 | 🟠 Sunrisers Hyderabad | 9.52% |
| 9 | 🔷 Gujarat Titans | 9.51% |
| 10 | 🔴 Punjab Kings | 8.07% |

> **Predicted Winner: Royal Challengers Bengaluru (11.26%)**

**Method:** Stacking Ensemble + Current-Strength Bayesian Update
**Weights:** Squad strength 35% | Recent form 30% | Model 30% | Playoff history 5%

Source: `outputs/results/prediction_2026.json`

---

## 📊 Model Performance

| Model | CV Accuracy | Test Accuracy | Test AUC | CV Std |
|-------|-------------|---------------|----------|--------|
| Random Forest | 0.6350 | **0.6711** | 0.6995 | ±0.0138 |
| XGBoost | 0.6300 | 0.6402 | 0.7120 | ±0.0124 |
| LightGBM | **0.6477** | 0.6600 | **0.7138** | ±0.0102 |
| Neural Network | 0.6080 | 0.6049 | 0.6141 | ±0.0127 |
| ExtraTrees | 0.6444 | 0.6512 | 0.7083 | ±0.0060 |
| Ensemble | - | 0.6424 | 0.7049 | - |

- **Best CV accuracy:** LightGBM (0.6477)
- **Best test accuracy:** Random Forest (0.6711)
- **Best AUC-ROC:** LightGBM (0.7138)
- **Most stable:** ExtraTrees (CV std ±0.006)

Source: `outputs/results/model_results.json`

---

## 📈 Output Visualizations

All charts use a premium dark theme with vibrant colors and IPL logo watermark.

### Core Charts

Generated via `python main.py --mode visualize`:

| Chart | Description | File |
|-------|-------------|------|
| Win Probability | Horizontal bar chart with gradient colors | `win_probability.png` |
| Model Comparison | Teal/coral bar chart of CV vs test accuracy | `model_comparison.png` |
| Historical Win Rates | Team win rate trends over 18 seasons | `historical_win_rates.png` |

### Extra Charts

Generated via `python -m src.prediction.extra_charts`:

| Chart | Description | File |
|-------|-------------|------|
| 🕸️ Team DNA Radar | 5-dimension radar (win rate, form, squad, batting, bowling) | `team_radar.png` |
| 🔥 Head-to-Head Heatmap | All-time H2H win rates between all 10 teams | `h2h_heatmap.png` |
| 🍩 Donut Chart | Win probability ring chart with IPL logo center | `win_probability_donut.png` |
| 🏆 Champions Timeline | IPL winners 2008-2025 with team colors | `title_timeline.png` |
| 📊 Model Radar | Multi-metric model comparison (CV, test, AUC, stability) | `model_radar.png` |
| 📈 Season Dominance | Stacked area chart of cumulative wins by team | `season_dominance.png` |

All files are saved in `outputs/results/`.

---

## 📁 Data

**Primary training source:**
- `IPL.csv` — Real IPL ball-by-ball data (2008-2025, ~278K deliveries, 1100+ matches)

> ⚠️ `IPL.csv` is stored via **Git LFS**. If you download as ZIP, the file won't resolve. Clone with `git lfs clone` instead.

**Generated pipeline artifacts:**
- `data/raw/matches.csv` — Match-level summary (2264 matches)
- `data/raw/player_stats.csv` — Per-season player batting/bowling stats
- `data/raw/teams.json` — Team metadata (10 active franchises)
- `data/processed/matches_processed.csv` — Preprocessed match data
- `data/processed/features.csv` — Engineered feature matrix (31 features)
- `data/db/ipl.db` — SQLite database

**2026 fixture input:**
- `ipl-2026-UTC.csv`

---

## 🗂️ Project Structure

```
IPL-Winner-Prediction-2026/
├── config.py                  # Central configuration
├── main.py                    # Main entry point
├── IPL.csv                    # Ball-by-ball data (Git LFS)
├── ipl-2026-UTC.csv           # 2026 schedule
├── requirements.txt
├── data/
│   ├── raw/                   # Extracted CSVs & JSON
│   ├── processed/             # Feature-engineered data
│   └── db/                    # SQLite database
├── src/
│   ├── data/                  # Data extraction, ingestion, preprocessing
│   ├── features/              # Feature engineering & team strength
│   ├── models/                # ML model implementations
│   └── prediction/
│       ├── predict_2026.py    # Tournament prediction logic
│       ├── visualize.py       # Core charts (3 charts)
│       └── extra_charts.py    # Extra charts (6 charts)
├── outputs/
│   ├── models/                # Saved model .pkl files
│   └── results/               # Predictions JSON + all charts
├── notebooks/
└── tests/
```

---

## 🚀 Setup


# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- Python 3.10+
- numpy, pandas, scikit-learn
- xgboost, lightgbm
- matplotlib, seaborn
- shap, optuna, joblib

---

## ▶️ Run Pipeline

**Run all steps at once:**
```bash
python main.py --mode all
```

**Or run each step individually:**
```bash
python main.py --mode setup      # Extract data & engineer features
python main.py --mode train      # Train all models
python main.py --mode predict    # Predict 2026 winner
python main.py --mode visualize  # Generate core charts
```

**Generate extra charts:**
```bash
python -m src.prediction.extra_charts
```

---

## 🏟️ Generate Match-by-Match Predictions (2026 schedule)

Input file must exist at `ipl-2026-UTC.csv`.

Output file:
- `outputs/results/ipl_2026_match_predictions.csv`

---

## 🧪 Tests

```bash
python -m pytest tests -v
```

---


