"""
Visualization module: plots for model performance and 2026 predictions.

Features:
  - Vibrant gradient color palettes
  - Dark premium theme
  - IPL logo watermark on all charts
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import RESULTS_DIR, FEATURES_CSV, BASE_DIR

# IPL logo path
IPL_LOGO_PATH = os.path.join(BASE_DIR, "outputs", "ipl_logo.png")

# Team-specific palette (vibrant)
PALETTE = {
    "CSK":  "#FFD700",
    "MI":   "#0078D7",
    "RCB":  "#FF2D2D",
    "KKR":  "#6A0DAD",
    "DC":   "#1E90FF",
    "PBKS": "#FF4757",
    "RR":   "#00CED1",
    "SRH":  "#FF8C00",
    "LSG":  "#00E676",
    "GT":   "#1C3A5C",
}

# Dark theme colors
BG_COLOR = "#0D1117"
BG_COLOR_LIGHTER = "#161B22"
TEXT_COLOR = "#E6EDF3"
GRID_COLOR = "#30363D"
ACCENT_GOLD = "#FFD700"

# Gradient palettes for charts
WIN_PROB_GRADIENT = ["#FF6B6B", "#FF8E53", "#FFD93D", "#6BCB77", "#4D96FF"]
MODEL_COLORS = {
    "cv":   ["#00D2FF", "#3A7BD5"],   # teal-blue gradient
    "test": ["#FF6B6B", "#FF4757"],   # coral-red gradient
}


def _setup_dark_style():
    """Apply dark premium theme to matplotlib."""
    plt.rcParams.update({
        "figure.facecolor":    BG_COLOR,
        "axes.facecolor":      BG_COLOR_LIGHTER,
        "axes.edgecolor":      GRID_COLOR,
        "axes.labelcolor":     TEXT_COLOR,
        "text.color":          TEXT_COLOR,
        "xtick.color":         TEXT_COLOR,
        "ytick.color":         TEXT_COLOR,
        "grid.color":          GRID_COLOR,
        "grid.alpha":          0.3,
        "legend.facecolor":    BG_COLOR_LIGHTER,
        "legend.edgecolor":    GRID_COLOR,
        "legend.labelcolor":   TEXT_COLOR,
        "font.family":         "sans-serif",
        "font.size":           11,
    })


def _add_logo_watermark(ax, alpha=0.08):
    """Add IPL logo as a centered watermark on the axes."""
    if not os.path.exists(IPL_LOGO_PATH):
        return
    try:
        logo = mpimg.imread(IPL_LOGO_PATH)
        ax.imshow(
            logo,
            aspect="auto",
            extent=ax.get_xlim() + ax.get_ylim(),
            alpha=alpha,
            zorder=0,
        )
    except Exception:
        pass


def _add_logo_watermark_after_draw(fig, ax, alpha=0.08):
    """Add logo watermark after all data is plotted (uses final axis limits)."""
    if not os.path.exists(IPL_LOGO_PATH):
        return
    try:
        logo = mpimg.imread(IPL_LOGO_PATH)
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.imshow(
            logo,
            aspect="auto",
            extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
            alpha=alpha,
            zorder=0,
        )
    except Exception:
        pass


def _gradient_colors(n, cmap_name="YlOrRd_r"):
    """Generate n distinct colors from a colormap."""
    cmap = plt.cm.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]


def plot_win_probability_bar(rankings: list, save_path: str = None):
    """Horizontal bar chart of win probabilities with gradient colors and logo."""
    _setup_dark_style()

    fig, ax = plt.subplots(figsize=(12, 8))

    teams = [r["team_name"] for r in rankings]
    probs = [r["win_probability"] for r in rankings]
    team_ids = [r["team_id"] for r in rankings]

    # Use a vibrant gradient from gold (#FFD700) to crimson (#DC143C)
    n = len(teams)
    cmap = LinearSegmentedColormap.from_list(
        "ipl_gradient", ["#DC143C", "#FF4500", "#FF8C00", "#FFD700", "#7FFF00"], N=n
    )
    colors = [cmap(i / (n - 1)) for i in range(n)]

    bars = ax.barh(
        teams[::-1], probs[::-1],
        color=colors[::-1],
        edgecolor="none",
        height=0.65,
        zorder=3,
    )

    # Add glow effect with slightly wider transparent bars
    for bar, c in zip(bars, colors[::-1]):
        ax.barh(
            bar.get_y() + bar.get_height() / 2,
            bar.get_width(),
            height=bar.get_height() * 1.1,
            color=c, alpha=0.15, zorder=2,
        )

    ax.set_xlabel("Win Probability (%)", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_title(
        "IPL 2026 WINNER PREDICTION",
        fontsize=20, fontweight="bold", color=ACCENT_GOLD, pad=20,
    )
    ax.text(
        0.5, 1.02,
        "Stacking Ensemble + Bayesian Update  |  Trained on Real IPL Data (2008-2025)",
        transform=ax.transAxes, ha="center", fontsize=10, color="#8B949E",
    )
    ax.set_xlim(0, max(probs) * 1.35)

    for bar, prob in zip(bars, probs[::-1]):
        ax.text(
            bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
            f"{prob:.2f}%", va="center", fontsize=12, fontweight="bold",
            color=ACCENT_GOLD,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="x", alpha=0.15, zorder=1)

    _add_logo_watermark_after_draw(fig, ax, alpha=0.06)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "win_probability.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Chart saved: {save_path}")


def plot_model_comparison(save_path: str = None):
    """Bar chart comparing model test accuracies with teal/coral theme."""
    _setup_dark_style()

    results_file = os.path.join(RESULTS_DIR, "model_results.json")
    if not os.path.exists(results_file):
        print("model_results.json not found, skipping model comparison plot.")
        return

    with open(results_file) as f:
        results = json.load(f)

    models = list(results.keys())
    test_accs = [results[m]["test_accuracy"] * 100 for m in models]
    cv_accs   = [results[m].get("cv_accuracy", 0) * 100 for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7))

    # CV accuracy bars — teal gradient
    cv_colors = _gradient_colors(len(models), "cool")
    bars1 = ax.bar(
        x - width / 2, cv_accs, width,
        label="CV Accuracy",
        color="#00CED1", edgecolor="none", alpha=0.9, zorder=3,
    )

    # Test accuracy bars — coral/orange
    bars2 = ax.bar(
        x + width / 2, test_accs, width,
        label="Test Accuracy",
        color="#FF6347", edgecolor="none", alpha=0.9, zorder=3,
    )

    ax.set_xlabel("Model", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_title(
        "MODEL PERFORMANCE COMPARISON",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=20,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [m.replace("_", "\n").upper() for m in models],
        fontsize=10, fontweight="bold",
    )
    ax.set_ylim(0, 110)
    ax.legend(fontsize=12, loc="upper right", framealpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, zorder=1)

    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1,
                f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold",
                color="#00CED1",
            )
    for bar in bars2:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1,
                f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold",
                color="#FF6347",
            )

    _add_logo_watermark_after_draw(fig, ax, alpha=0.06)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Model comparison chart saved: {save_path}")


def plot_feature_importance(importances: pd.Series, model_name: str, save_path: str = None):
    """Horizontal bar chart of feature importances with gradient."""
    _setup_dark_style()

    fig, ax = plt.subplots(figsize=(10, 7))
    sorted_imp = importances.sort_values()
    n = len(sorted_imp)
    colors = _gradient_colors(n, "plasma")

    sorted_imp.plot(kind="barh", ax=ax, color=colors, edgecolor="none", zorder=3)
    ax.set_title(
        f"FEATURE IMPORTANCE - {model_name.upper()}",
        fontsize=16, fontweight="bold", color=ACCENT_GOLD,
    )
    ax.set_xlabel("Importance Score", fontsize=13, fontweight="bold", color=ACCENT_GOLD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.15, zorder=1)

    _add_logo_watermark_after_draw(fig, ax, alpha=0.06)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, f"feature_importance_{model_name}.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Feature importance chart saved: {save_path}")


def plot_historical_win_rates(save_path: str = None):
    """Line chart of team win rates per season with dark theme and logo."""
    _setup_dark_style()

    df = pd.read_csv(FEATURES_CSV)
    from config import ACTIVE_TEAMS_2026
    season_min = int(df["season"].min())
    season_max = int(df["season"].max())

    season_rates = {}
    for season, grp in df.groupby("season"):
        for team in ACTIVE_TEAMS_2026:
            t1 = grp[grp["team1"] == team]
            t2 = grp[grp["team2"] == team]
            played = len(t1) + len(t2)
            if played == 0:
                continue
            wins = t1["team1_won"].sum() + (1 - t2["team1_won"]).sum()
            season_rates.setdefault(team, {})[season] = wins / played

    fig, ax = plt.subplots(figsize=(16, 8))
    for team, rates in season_rates.items():
        seasons = sorted(rates.keys())
        wr = [rates[s] for s in seasons]
        color = PALETTE.get(team, "#888888")
        ax.plot(
            seasons, wr,
            marker="o", label=team,
            color=color, linewidth=2.5, markersize=6,
            markeredgecolor="white", markeredgewidth=0.5,
            zorder=3, alpha=0.9,
        )

    ax.set_xlabel("Season", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_ylabel("Win Rate", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_title(
        f"IPL TEAM WIN RATES BY SEASON ({season_min}-{season_max})",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=20,
    )
    ax.legend(
        bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=10,
        framealpha=0.8, fancybox=True,
    )
    ax.grid(True, alpha=0.15, zorder=1)
    ax.set_ylim(0, 1.05)

    _add_logo_watermark_after_draw(fig, ax, alpha=0.06)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "historical_win_rates.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Historical win rates chart saved: {save_path}")


def generate_all_charts():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pred_file = os.path.join(RESULTS_DIR, "prediction_2026.json")
    if os.path.exists(pred_file):
        with open(pred_file) as f:
            data = json.load(f)
        plot_win_probability_bar(data["rankings"])

    plot_model_comparison()
    plot_historical_win_rates()
    print("\nAll charts generated in:", RESULTS_DIR)


if __name__ == "__main__":
    generate_all_charts()
