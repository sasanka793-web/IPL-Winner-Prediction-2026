"""
Extra visualizations for IPL 2026 prediction project.

Charts:
  1. Radar Chart         – Team DNA (batting, bowling, form, squad, win rate)
  2. Head-to-Head Heatmap – Historical H2H win rates between all 10 teams
  3. Donut Chart          – IPL 2026 win probability distribution
  4. Title History        – Timeline of IPL champions (2008-2025)
  5. Model Metrics Radar  – Multi-metric comparison across all models
  6. Season Dominance     – Stacked area chart of cumulative wins over seasons
"""
import os
import sys
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    RESULTS_DIR, FEATURES_CSV, PROCESSED_MATCHES_CSV,
    ACTIVE_TEAMS_2026, TEAMS, BASE_DIR,
)

# IPL logo path
IPL_LOGO_PATH = os.path.join(BASE_DIR, "outputs", "ipl_logo.png")

# Vibrant team palette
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

# Dark theme
BG_COLOR = "#0D1117"
BG_COLOR_LIGHTER = "#161B22"
TEXT_COLOR = "#E6EDF3"
GRID_COLOR = "#30363D"
ACCENT_GOLD = "#FFD700"

# IPL title winners (real data)
IPL_CHAMPIONS = {
    2008: "RR", 2009: "DC_OLD", 2010: "CSK", 2011: "CSK", 2012: "KKR",
    2013: "MI", 2014: "KKR", 2015: "MI", 2016: "SRH", 2017: "MI",
    2018: "CSK", 2019: "MI", 2020: "MI", 2021: "CSK", 2022: "GT",
    2023: "CSK", 2024: "KKR", 2025: "RCB",
}

# Squad strength from predict_2026
SQUAD_STRENGTH = {
    "RCB": 9.2, "MI": 9.0, "KKR": 8.8, "SRH": 8.5, "CSK": 8.3,
    "RR": 8.2, "GT": 8.0, "LSG": 7.8, "DC": 7.5, "PBKS": 7.3,
}


def _setup_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    BG_COLOR_LIGHTER,
        "axes.edgecolor":    GRID_COLOR,
        "axes.labelcolor":   TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "grid.color":        GRID_COLOR,
        "grid.alpha":        0.3,
        "legend.facecolor":  BG_COLOR_LIGHTER,
        "legend.edgecolor":  GRID_COLOR,
        "legend.labelcolor": TEXT_COLOR,
        "font.family":       "sans-serif",
        "font.size":         11,
    })


def _add_logo_watermark(ax, alpha=0.06):
    if not os.path.exists(IPL_LOGO_PATH):
        return
    try:
        logo = mpimg.imread(IPL_LOGO_PATH)
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.imshow(
            logo, aspect="auto",
            extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
            alpha=alpha, zorder=0,
        )
    except Exception:
        pass


# ─── 1. RADAR CHART: Team DNA ────────────────────────────────────────────────

def plot_team_radar(save_path: str = None):
    """Radar chart comparing all 10 teams across 5 dimensions."""
    _setup_dark_style()

    df = pd.read_csv(PROCESSED_MATCHES_CSV)

    # Compute dimensions for each team
    dimensions = ["All-Time\nWin Rate", "Recent Form\n(Last 3yr)", "Squad\nStrength",
                   "Batting\nPower", "Bowling\nPower"]
    num_dims = len(dimensions)

    team_data = {}
    for team in ACTIVE_TEAMS_2026:
        # All-time win rate
        t1 = df[df["team1"] == team]
        t2 = df[df["team2"] == team]
        played = len(t1) + len(t2)
        wins = t1["team1_won"].sum() + (1 - t2["team1_won"]).sum() if played > 0 else 0
        alltime_wr = wins / max(played, 1)

        # Recent form (last 3 seasons)
        recent = df[df["season"] >= 2023]
        t1r = recent[recent["team1"] == team]
        t2r = recent[recent["team2"] == team]
        played_r = len(t1r) + len(t2r)
        wins_r = t1r["team1_won"].sum() + (1 - t2r["team1_won"]).sum() if played_r > 0 else 0
        recent_wr = wins_r / max(played_r, 1)

        # Squad strength (normalized 0-1)
        squad = SQUAD_STRENGTH.get(team, 7.5) / 10

        # Batting power (average win-by-wickets when chasing — batting dominance)
        team_wins_chasing = df[((df["team1"] == team) & (df["team1_won"] == 1) & (df["win_by_wickets"] > 0)) |
                               ((df["team2"] == team) & (df["team1_won"] == 0) & (df["win_by_wickets"] > 0))]
        bat_power = min(len(team_wins_chasing) / max(played, 1) * 2, 1.0)

        # Bowling power (average win-by-runs when defending — bowling dominance)
        team_wins_defending = df[((df["team1"] == team) & (df["team1_won"] == 1) & (df["win_by_runs"] > 0)) |
                                  ((df["team2"] == team) & (df["team1_won"] == 0) & (df["win_by_runs"] > 0))]
        bowl_power = min(len(team_wins_defending) / max(played, 1) * 2, 1.0)

        team_data[team] = [alltime_wr, recent_wr, squad, bat_power, bowl_power]

    # Plot
    angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()
    angles += angles[:1]  # close the loop

    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    ax.set_facecolor(BG_COLOR_LIGHTER)
    fig.patch.set_facecolor(BG_COLOR)

    for team, values in team_data.items():
        vals = values + [values[0]]  # close
        color = PALETTE.get(team, "#888")
        ax.fill(angles, vals, alpha=0.08, color=color)
        ax.plot(angles, vals, linewidth=2.5, label=team, color=color,
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=8, color="#8B949E")
    ax.yaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.xaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.spines["polar"].set_color(GRID_COLOR)

    ax.set_title(
        "TEAM DNA - MULTI-DIMENSIONAL COMPARISON",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=30, y=1.08,
    )
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.3, 1.1),
        fontsize=10, framealpha=0.8, fancybox=True,
    )

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "team_radar.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Radar chart saved: {save_path}")


# ─── 2. HEAD-TO-HEAD HEATMAP ─────────────────────────────────────────────────

def plot_h2h_heatmap(save_path: str = None):
    """Heatmap of head-to-head win rates between all active teams."""
    _setup_dark_style()

    df = pd.read_csv(PROCESSED_MATCHES_CSV)
    teams = sorted(ACTIVE_TEAMS_2026)

    h2h = pd.DataFrame(0.5, index=teams, columns=teams)

    for t1, t2 in itertools.combinations(teams, 2):
        matches_t1_home = df[(df["team1"] == t1) & (df["team2"] == t2)]
        matches_t2_home = df[(df["team1"] == t2) & (df["team2"] == t1)]

        t1_wins = matches_t1_home["team1_won"].sum() + (1 - matches_t2_home["team1_won"]).sum()
        total = len(matches_t1_home) + len(matches_t2_home)

        if total > 0:
            wr = t1_wins / total
            h2h.loc[t1, t2] = wr
            h2h.loc[t2, t1] = 1 - wr

    # Custom colormap: red (losing) → dark center → green (winning)
    from matplotlib.colors import LinearSegmentedColormap
    colors_cmap = ["#FF4757", "#FF6B6B", BG_COLOR_LIGHTER, "#00E676", "#00C853"]
    cmap = LinearSegmentedColormap.from_list("h2h", colors_cmap)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(h2h.values, cmap=cmap, vmin=0.2, vmax=0.8, aspect="auto")

    ax.set_xticks(range(len(teams)))
    ax.set_yticks(range(len(teams)))
    ax.set_xticklabels(teams, fontsize=11, fontweight="bold", rotation=45, ha="right")
    ax.set_yticklabels(teams, fontsize=11, fontweight="bold")

    # Annotate cells
    for i in range(len(teams)):
        for j in range(len(teams)):
            val = h2h.values[i, j]
            if i == j:
                text = "-"
                color = "#8B949E"
            else:
                text = f"{val:.0%}"
                color = "white" if 0.35 < val < 0.65 else ("white")
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)

    ax.set_title(
        "HEAD-TO-HEAD WIN RATES (ALL TIME)",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=20,
    )
    ax.text(
        0.5, -0.08,
        "Row team win % against column team",
        transform=ax.transAxes, ha="center", fontsize=10, color="#8B949E",
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Win Rate", fontsize=12, color=TEXT_COLOR)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "h2h_heatmap.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"H2H heatmap saved: {save_path}")


# ─── 3. DONUT CHART ──────────────────────────────────────────────────────────

def plot_donut_chart(save_path: str = None):
    """Donut/ring chart of IPL 2026 win probabilities."""
    _setup_dark_style()

    pred_file = os.path.join(RESULTS_DIR, "prediction_2026.json")
    if not os.path.exists(pred_file):
        print("prediction_2026.json not found, skipping donut chart.")
        return

    with open(pred_file) as f:
        data = json.load(f)

    rankings = data["rankings"]
    labels = [r["team_id"] for r in rankings]
    sizes = [r["win_probability"] for r in rankings]
    colors = [PALETTE.get(tid, "#888") for tid in labels]

    fig, ax = plt.subplots(figsize=(11, 11))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors,
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        pctdistance=0.82,
        wedgeprops=dict(width=0.35, edgecolor=BG_COLOR, linewidth=2.5),
        textprops=dict(color=TEXT_COLOR, fontweight="bold", fontsize=11),
    )

    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight("bold")
        autotext.set_color("white")
        autotext.set_path_effects([pe.withStroke(linewidth=2, foreground=BG_COLOR)])

    # Add IPL logo in center
    if os.path.exists(IPL_LOGO_PATH):
        try:
            logo = mpimg.imread(IPL_LOGO_PATH)
            logo_ax = fig.add_axes([0.32, 0.32, 0.36, 0.36], zorder=5)
            logo_ax.imshow(logo)
            logo_ax.axis("off")
        except Exception:
            pass

    # Custom legend
    legend_labels = [f"{labels[i]}  ({sizes[i]:.1f}%)" for i in range(len(labels))]
    legend = ax.legend(
        wedges, legend_labels,
        title="Teams",
        loc="center left",
        bbox_to_anchor=(0.92, 0, 0.5, 1),
        fontsize=11,
        framealpha=0.8,
        title_fontsize=13,
    )
    legend.get_title().set_color(ACCENT_GOLD)
    legend.get_title().set_fontweight("bold")

    ax.set_title(
        "IPL 2026 WIN PROBABILITY",
        fontsize=20, fontweight="bold", color=ACCENT_GOLD, pad=25, y=1.02,
    )

    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "win_probability_donut.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Donut chart saved: {save_path}")


# ─── 4. TITLE HISTORY TIMELINE ───────────────────────────────────────────────

def plot_title_timeline(save_path: str = None):
    """Timeline bar showing IPL champions from 2008 to 2025."""
    _setup_dark_style()

    years = sorted(IPL_CHAMPIONS.keys())
    winners = [IPL_CHAMPIONS[y] for y in years]

    # Map retired teams to display names
    display_names = {
        "DC_OLD": "DCH", "RPS": "RPS", "GL": "GL", "PW": "PW", "KTK": "KTK",
    }

    fig, ax = plt.subplots(figsize=(18, 6))

    for i, (year, winner) in enumerate(zip(years, winners)):
        color = PALETTE.get(winner, "#555555")
        display = display_names.get(winner, winner)

        # Bar
        bar = ax.bar(year, 1, color=color, edgecolor=BG_COLOR, width=0.8, zorder=3)

        # Team label
        ax.text(year, 0.5, display, ha="center", va="center",
                fontsize=12, fontweight="bold", color="white",
                path_effects=[pe.withStroke(linewidth=2, foreground="#000000")],
                zorder=4)

        # Trophy emoji (year)
        ax.text(year, 1.12, str(year), ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=ACCENT_GOLD, zorder=4)

    ax.set_xlim(years[0] - 0.8, years[-1] + 0.8)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], fontsize=9, rotation=45, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Count titles per team
    title_counts = {}
    for w in winners:
        mapped = display_names.get(w, w)
        title_counts[mapped] = title_counts.get(mapped, 0) + 1

    subtitle_parts = [f"{t}: {c}" for t, c in
                       sorted(title_counts.items(), key=lambda x: -x[1])]
    ax.text(
        0.5, -0.18, "Title Count:  " + "  |  ".join(subtitle_parts),
        transform=ax.transAxes, ha="center", fontsize=10, color="#8B949E",
    )

    ax.set_title(
        "IPL CHAMPIONS TIMELINE (2008-2025)",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=25,
    )

    _add_logo_watermark(ax, alpha=0.04)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "title_timeline.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Title timeline saved: {save_path}")


# ─── 5. MODEL METRICS RADAR ──────────────────────────────────────────────────

def plot_model_radar(save_path: str = None):
    """Radar chart comparing all models across CV, test accuracy, and AUC."""
    _setup_dark_style()

    results_file = os.path.join(RESULTS_DIR, "model_results.json")
    if not os.path.exists(results_file):
        print("model_results.json not found, skipping model radar.")
        return

    with open(results_file) as f:
        results = json.load(f)

    metrics = ["CV Accuracy", "Test Accuracy", "AUC-ROC", "Stability\n(1 - CV Std)"]
    num_metrics = len(metrics)

    model_colors = {
        "random_forest":  "#FF6B6B",
        "xgboost":        "#FFD93D",
        "lightgbm":       "#00CED1",
        "neural_network": "#6A0DAD",
        "extra_trees":    "#00E676",
        "ensemble":       "#FF8C00",
    }

    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    ax.set_facecolor(BG_COLOR_LIGHTER)
    fig.patch.set_facecolor(BG_COLOR)

    for model_name, model_data in results.items():
        cv = model_data.get("cv_accuracy", 0)
        test = model_data.get("test_accuracy", 0)
        auc = model_data.get("test_roc_auc", 0)
        stability = 1 - model_data.get("cv_std", 0.02)

        values = [cv, test, auc, stability]
        values += [values[0]]

        color = model_colors.get(model_name, "#888")
        label = model_name.replace("_", " ").title()

        ax.fill(angles, values, alpha=0.1, color=color)
        ax.plot(angles, values, linewidth=2.5, label=label, color=color,
                marker="o", markersize=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12, fontweight="bold", color=TEXT_COLOR)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.set_yticklabels(["0.6", "0.7", "0.8", "0.9"], fontsize=8, color="#8B949E")
    ax.yaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.xaxis.grid(True, color=GRID_COLOR, alpha=0.3)
    ax.spines["polar"].set_color(GRID_COLOR)

    ax.set_title(
        "MODEL PERFORMANCE RADAR",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=30, y=1.08,
    )
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.35, 1.1),
        fontsize=10, framealpha=0.8, fancybox=True,
    )

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "model_radar.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Model radar saved: {save_path}")


# ─── 6. SEASON DOMINANCE – STACKED AREA ──────────────────────────────────────

def plot_season_dominance(save_path: str = None):
    """Stacked area chart of cumulative wins per team over seasons."""
    _setup_dark_style()

    df = pd.read_csv(PROCESSED_MATCHES_CSV)
    teams = ACTIVE_TEAMS_2026

    season_wins = {}
    for season, grp in df.groupby("season"):
        for team in teams:
            t1 = grp[(grp["team1"] == team) & (grp["team1_won"] == 1)]
            t2 = grp[(grp["team2"] == team) & (grp["team1_won"] == 0)]
            wins = len(t1) + len(t2)
            season_wins.setdefault(team, {})[int(season)] = wins

    all_seasons = sorted(df["season"].unique())

    fig, ax = plt.subplots(figsize=(16, 8))

    # Compute cumulative wins
    cum_data = {}
    for team in teams:
        cumulative = []
        total = 0
        for s in all_seasons:
            total += season_wins.get(team, {}).get(int(s), 0)
            cumulative.append(total)
        cum_data[team] = cumulative

    # Sort teams by total wins (most on top)
    sorted_teams = sorted(teams, key=lambda t: cum_data[t][-1], reverse=True)

    y_stack = np.zeros(len(all_seasons))
    for team in reversed(sorted_teams):
        y_vals = np.array(cum_data[team])
        color = PALETTE.get(team, "#888")
        ax.fill_between(all_seasons, y_stack, y_stack + y_vals,
                         alpha=0.7, color=color, label=team, zorder=3,
                         edgecolor=BG_COLOR, linewidth=0.5)
        y_stack += y_vals

    ax.set_xlabel("Season", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_ylabel("Cumulative Wins", fontsize=14, fontweight="bold", color=ACCENT_GOLD)
    ax.set_title(
        "SEASON DOMINANCE - CUMULATIVE WINS BY TEAM",
        fontsize=18, fontweight="bold", color=ACCENT_GOLD, pad=20,
    )
    ax.legend(
        loc="upper left", fontsize=10, framealpha=0.8,
        fancybox=True, ncol=2,
    )
    ax.grid(axis="y", alpha=0.15, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(all_seasons[0], all_seasons[-1])

    _add_logo_watermark(ax, alpha=0.04)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "season_dominance.png")
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Season dominance chart saved: {save_path}")


# ─── GENERATE ALL EXTRA CHARTS ───────────────────────────────────────────────

def generate_extra_charts():
    """Generate all 6 additional chart types."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\n" + "=" * 60)
    print("  GENERATING EXTRA CHARTS")
    print("=" * 60)

    plot_team_radar()
    plot_h2h_heatmap()
    plot_donut_chart()
    plot_title_timeline()
    plot_model_radar()
    plot_season_dominance()

    print("\nAll extra charts generated in:", RESULTS_DIR)


if __name__ == "__main__":
    generate_extra_charts()
