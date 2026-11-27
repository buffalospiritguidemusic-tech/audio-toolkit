"""
modules/artist_data_lab.py
──────────────────────────
Integration of the Fleetwood Mac *Rumours* (1977) Sonic Analysis Engine & Artist Data Science Lab.

Exposes all 6 analytical workflows from `rumours_app.py`:
  1. Album Overview & Z-Scored Acoustic Fingerprint Heatmap (`render_album_heatmap`)
  2. Mood Quadrants Scatter Explorer (`render_mood_quadrants`)
  3. k-Nearest-Neighbours (`k-NN`) Sonic Similarity Recommender ("Sounds Like…") (`find_sonic_neighbours`)
  4. Single Track Z-Score Fingerprint & Pearson Correlation Matrix (`render_correlation_and_fingerprint`)
  5. Custom Track / YouTube Benchmark vs. Fleetwood Mac *Rumours* (`benchmark_custom_track_against_album`)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR
from modules.analyzer import analyze

CSV_PATH = Path(__file__).parent / "rumours_analysis_results.csv"

NUMERIC_COLS = [
    "Intensity",
    "Brightness (Centroid)",
    "Spectral Bandwidth",
    "Spectral Rolloff",
    "Zero Crossing Rate",
    "Rhythmic Complexity",
    "Timbral Texture (MFCC)",
    "Tonal Dissonance (Tonnetz)",
    "Sonic Flatness",
    "Spectral Contrast",
]

MOOD_COLORS = {
    "Upbeat": "#f08cff",
    "Calm": "#5fc8ff",
    "Melancholic": "#8b9fff",
    "Aggressive": "#ff6b6b",
}


def load_rumours_dataset() -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Load the 10-track Fleetwood Mac *Rumours* dataset and its z-scored feature matrix."""
    df = pd.read_csv(CSV_PATH)
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
    return df, df_scaled, scaler


def get_album_kpi_summary_md() -> str:
    df, _, _ = load_rumours_dataset()
    avg_bpm = df["BPM"].mean()
    std_bpm = df["BPM"].std()
    dom_mood = df["Multi_Mood"].mode().iat[0]
    bright_track = df.loc[df["Brightness (Centroid)"].idxmax(), "Track"]
    bright_hz = df["Brightness (Centroid)"].max()
    return (
        f"### 📀 Fleetwood Mac — *Rumours* (1977) Sonic Benchmark Dataset\n"
        f"- **Tracks Analysed:** `{len(df)}` · **Sonic Features:** `{len(NUMERIC_COLS)}` acoustic dimensions\n"
        f"- **Average BPM:** `{avg_bpm:.1f} ± {std_bpm:.1f} BPM` · **Dominant Mood Archetype:** `{dom_mood}`\n"
        f"- **Brightest Track (Spectral Centroid):** `{bright_track}` (`{bright_hz:.0f} Hz`)"
    )


def render_album_overview_and_quadrants(
    x_feat: str = "Tonal Dissonance (Tonnetz)",
    y_feat: str = "Intensity",
) -> tuple[Path, Path]:
    """
    Render:
      1. The z-scored acoustic fingerprint heatmap across all tracks.
      2. The Mood Quadrants scatter plot (X vs Y feature, sized by BPM, colored by Multi_Mood).
    """
    df, df_scaled, _ = load_rumours_dataset()
    out_dir = OUTPUT_DIR / "_artist_data_lab"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")

    # Figure 1: Z-Scored Heatmap
    fig1, ax1 = plt.subplots(figsize=(11.5, 5.5), dpi=130, facecolor="#090d16")
    ax1.set_facecolor("#0f172a")
    heat = df_scaled.set_index("Track")[NUMERIC_COLS]
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="magma",
        center=0,
        linewidths=0.4,
        cbar_kws={"label": "Z-Score (Album-Relative)"},
        ax=ax1,
    )
    ax1.set_title("Fleetwood Mac · Rumours — Acoustic Fingerprint Heatmap (Z-Scored Features)", fontsize=12, fontweight="bold", color="#f8fafc")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    p1 = out_dir / "rumours_zscore_heatmap.png"
    fig1.tight_layout()
    fig1.savefig(p1, bbox_inches="tight", facecolor=fig1.get_facecolor())
    plt.close(fig1)

    # Figure 2: Mood Quadrants Scatter
    fig2, ax2 = plt.subplots(figsize=(10.5, 5.5), dpi=130, facecolor="#090d16")
    ax2.set_facecolor("#0f172a")
    sns.scatterplot(
        data=df,
        x=x_feat,
        y=y_feat,
        hue="Multi_Mood",
        size="BPM",
        sizes=(80, 340),
        palette=MOOD_COLORS,
        alpha=0.9,
        edgecolor="white",
        linewidth=1.2,
        ax=ax2,
    )
    for _, row in df.iterrows():
        ax2.annotate(
            row["Track"],
            (row[x_feat], row[y_feat]),
            xytext=(7, 6),
            textcoords="offset points",
            fontsize=9,
            color="#e2e8f0",
            fontweight="bold",
        )
    ax2.set_title(f"Mood Quadrants Explorer: {y_feat} vs. {x_feat} (Sized by BPM)", fontsize=12, fontweight="bold", color="#f8fafc")
    ax2.grid(alpha=0.2)
    p2 = out_dir / "rumours_mood_quadrants.png"
    fig2.tight_layout()
    fig2.savefig(p2, bbox_inches="tight", facecolor=fig2.get_facecolor())
    plt.close(fig2)

    return p1, p2


def find_sonic_neighbours_and_correlation(
    seed_track: str = "Dreams",
    k: int = 3,
) -> tuple[pd.DataFrame, Path, Path]:
    """
    Run k-Nearest-Neighbours (Euclidean distance in standardized 10-D z-space)
    for `seed_track`, and render:
      1. Side-by-side Z-score comparison heatmap + seed track fingerprint bar plot.
      2. Pearson Correlation Matrix + BPM Landscape across the album.
    """
    df, df_scaled, _ = load_rumours_dataset()
    if seed_track not in df["Track"].values:
        seed_track = str(df["Track"].iat[0])

    features = df_scaled.set_index("Track")[NUMERIC_COLS]
    knn = NearestNeighbors(metric="euclidean")
    knn.fit(features.values)
    target_idx = features.index.get_loc(seed_track)
    distances, indices = knn.kneighbors(
        features.iloc[target_idx, :].values.reshape(1, -1),
        n_neighbors=min(k + 1, len(features)),
    )

    matched_tracks = [features.index[i] for i in indices.flatten()[1:]]
    neighbours_df = pd.DataFrame(
        {
            "Rank": list(range(1, len(matched_tracks) + 1)),
            "Track": matched_tracks,
            "Euclidean Distance (Z-Space)": distances.flatten()[1:].round(3),
            "BPM": [round(float(df.loc[df["Track"] == t, "BPM"].iat[0]), 1) for t in matched_tracks],
            "Key": [str(df.loc[df["Track"] == t, "Key"].iat[0]) for t in matched_tracks],
            "Mood": [str(df.loc[df["Track"] == t, "Multi_Mood"].iat[0]) for t in matched_tracks],
        }
    )

    out_dir = OUTPUT_DIR / "_artist_data_lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # Figure 1: Seed Track Fingerprint + Neighbours Heatmap
    fig1, (ax_fp, ax_hm) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130, facecolor="#090d16")
    ax_fp.set_facecolor("#0f172a")
    stats = features.loc[seed_track].sort_values()
    sns.barplot(x=stats.values, y=stats.index, hue=stats.index, palette="magma", legend=False, ax=ax_fp)
    ax_fp.axvline(0, color="white", linewidth=1)
    ax_fp.set_title(f"Track Fingerprint: '{seed_track}' (Z-Scored)", fontsize=11, fontweight="bold", color="#38bdf8")
    ax_fp.set_xlabel("Z-Score vs Album Mean")

    compare_list = [seed_track] + matched_tracks
    compare_df = features.loc[compare_list]
    sns.heatmap(compare_df, annot=True, fmt=".2f", cmap="magma", center=0, linewidths=0.4, ax=ax_hm)
    ax_hm.set_title(f"k-NN Sonic Neighbours of '{seed_track}'", fontsize=11, fontweight="bold", color="#c084fc")
    plt.setp(ax_hm.get_xticklabels(), rotation=35, ha="right")
    p1 = out_dir / "rumours_knn_fingerprint.png"
    fig1.tight_layout()
    fig1.savefig(p1, bbox_inches="tight", facecolor=fig1.get_facecolor())
    plt.close(fig1)

    # Figure 2: Pearson Correlation Matrix
    fig2, ax_corr = plt.subplots(figsize=(9.5, 7), dpi=130, facecolor="#090d16")
    corr = df[NUMERIC_COLS].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"label": "Pearson r"},
        ax=ax_corr,
    )
    ax_corr.set_title("Acoustic Feature Pearson Correlation Matrix", fontsize=12, fontweight="bold", color="#f8fafc")
    plt.xticks(rotation=35, ha="right")
    p2 = out_dir / "rumours_correlation_matrix.png"
    fig2.tight_layout()
    fig2.savefig(p2, bbox_inches="tight", facecolor=fig2.get_facecolor())
    plt.close(fig2)

    return neighbours_df, p1, p2


def benchmark_custom_track_against_album(
    audio_path: str | Path,
) -> tuple[str, pd.DataFrame, Path]:
    """
    Analyze any user-uploaded audio file (or YouTube track), extract its 10-feature
    Rumours-compatible acoustic vector, find its closest Fleetwood Mac *Rumours* sonic
    neighbours via k-NN, and render a combined Z-Score Heatmap + Normalized Bar Comparison!
    """
    audio_path = Path(audio_path)
    meta = analyze(audio_path, save_json=False)
    r_feats = meta["song_dna"]["rumours_features"]
    track_label = f"★ {audio_path.stem[:26]}"

    df, _, _ = load_rumours_dataset()
    new_row = {"Track": track_label, "Energy_Label": 1, **r_feats}
    combined = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    scaler = StandardScaler()
    combined_scaled = combined.copy()
    combined_scaled[NUMERIC_COLS] = scaler.fit_transform(combined[NUMERIC_COLS])

    # Run k-NN to find which Fleetwood Mac tracks your song sounds closest to
    feat_mat = combined_scaled.set_index("Track")[NUMERIC_COLS]
    knn = NearestNeighbors(metric="euclidean")
    knn.fit(feat_mat.iloc[:-1].values)  # fit on the 10 Rumours album tracks
    dists, idxs = knn.kneighbors(feat_mat.iloc[-1:].values, n_neighbors=3)
    closest_tracks = [feat_mat.index[i] for i in idxs.flatten()]

    matches_df = pd.DataFrame(
        {
            "Rank": [1, 2, 3],
            "Closest Rumours Track": closest_tracks,
            "Sonic Distance (Z-Space)": dists.flatten().round(3),
            "Track BPM": [round(float(df.loc[df["Track"] == t, "BPM"].iat[0]), 1) for t in closest_tracks],
            "Track Key": [str(df.loc[df["Track"] == t, "Key"].iat[0]) for t in closest_tracks],
            "Track Mood": [str(df.loc[df["Track"] == t, "Multi_Mood"].iat[0]) for t in closest_tracks],
        }
    )

    out_dir = OUTPUT_DIR / "_artist_data_lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9.5), dpi=130, facecolor="#090d16")
    sns.heatmap(
        feat_mat,
        annot=True,
        fmt=".2f",
        cmap="magma",
        center=0,
        linewidths=0.4,
        cbar_kws={"label": "Z-Score"},
        ax=ax1,
    )
    ax1.set_title(f"Fleetwood Mac 'Rumours' + '{track_label}' — Z-Scored Acoustic Fingerprint Comparison", fontsize=11.5, fontweight="bold", color="#f8fafc")
    plt.setp(ax1.get_xticklabels(), rotation=25, ha="right")

    # Normalized bar chart: Your Track vs Album Mean
    ax2.set_facecolor("#0f172a")
    album_avgs = df[NUMERIC_COLS].mean()
    x = np.arange(len(NUMERIC_COLS))
    width = 0.36
    # Normalize each feature separately by its album max so all 10 features display on 0..1.2 scale
    col_maxes = combined[NUMERIC_COLS].abs().max().replace(0, 1)
    album_norm = (album_avgs / col_maxes).values
    new_norm = (pd.Series({k: r_feats[k] for k in NUMERIC_COLS}) / col_maxes).values

    ax2.bar(x - width / 2, album_norm, width, label="Rumours Album Average", color="#a855f7")
    ax2.bar(x + width / 2, new_norm, width, label=track_label, color="#38bdf8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(NUMERIC_COLS, rotation=25, ha="right")
    ax2.set_ylabel("Normalized Relative Magnitude")
    ax2.set_title(f"10-Feature Acoustic DNA Comparison: '{track_label}' vs. Rumours Album Average", fontsize=11.5, fontweight="bold", color="#38bdf8")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.2)

    out_png = out_dir / f"{audio_path.stem}_vs_rumours.png"
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    summary_md = (
        f"### 🎯 Acoustic Benchmark: `{audio_path.name}` vs. Fleetwood Mac — *Rumours*\n"
        f"- **Your Track BPM:** `{r_feats['BPM']:.1f} BPM` · **Key:** `{meta['key']}` (`{meta['camelot_code']}`) · **Mood Archetype:** `{r_feats['Multi_Mood']}`\n"
        f"- **#1 Closest Sonic Match on *Rumours*:** **`{closest_tracks[0]}`** (Euclidean Z-Distance: `{dists.flatten()[0]:.2f}`)"
    )
    return summary_md, matches_df, out_png
