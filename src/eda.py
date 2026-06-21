"""
eda.py
------
Eksplorativna analiza podataka (EDA).
Čuva sve grafike u results/figures/.

Pokretanje:
    python src/eda.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR  = BASE_DIR / "data" / "raw"
FIG_DIR  = BASE_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


def load():
    df = pd.read_csv(RAW_DIR / "life_expectancy.csv")
    df.columns = df.columns.str.strip()
    return df


# 1. Raspodela ciljne promenljive
def plot_target_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["Life expectancy"].dropna(), bins=30, color="#3498db", edgecolor="white")
    axes[0].set_title("Raspodela životnog veka")
    axes[0].set_xlabel("Životni vek (godine)")
    axes[0].set_ylabel("Broj zemalja")

    axes[1].boxplot(df["Life expectancy"].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#3498db", alpha=0.7))
    axes[1].set_title("Boxplot životnog veka")
    axes[1].set_ylabel("Životni vek (godine)")

    fig.suptitle("Analiza ciljne promenljive — Life Expectancy", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_target_distribution.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Raspodela ciljne promenljive → eda_target_distribution.png")


# 2. Heatmapa korelacija
def plot_correlation_heatmap(df):
    num_df = df.select_dtypes(include="number")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="coolwarm", center=0,
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Korelaciona matrica atributa", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Korelaciona matrica → eda_correlation_heatmap.png")


# 3. Top korelacije sa ciljnom promenljivom
def plot_top_correlations(df):
    num_df = df.select_dtypes(include="number")
    corr_target = num_df.corr()["Life expectancy"].drop("Life expectancy").sort_values()

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in corr_target]
    corr_target.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_title("Korelacija atributa sa životnim vekom", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson korelacija")
    ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_correlations_with_target.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Korelacije sa ciljnom promenljivom → eda_correlations_with_target.png")

    print("\n  Top 5 pozitivnih korelacija:")
    print(corr_target.tail(5).to_string())
    print("\n  Top 5 negativnih korelacija:")
    print(corr_target.head(5).to_string())


# 4. Boxplotovi za detekciju anomalija
def plot_boxplots(df):
    cols = ["GDP", "Adult Mortality", "infant deaths", "percentage expenditure",
            "Population", "HIV/AIDS"]
    cols = [c for c in cols if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        axes[i].boxplot(df[col].dropna(), patch_artist=True,
                        boxprops=dict(facecolor="#f39c12", alpha=0.7))
        axes[i].set_title(col)
        axes[i].set_ylabel("Vrednost")

    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Boxplotovi — detekcija ekstremnih vrednosti", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_boxplots_outliers.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Boxplotovi anomalija → eda_boxplots_outliers.png")


# 5. Razvijene vs. zemlje u razvoju
def plot_status_comparison(df):
    if "Status" not in df.columns:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, status in zip(axes, ["Developing", "Developed"]):
        subset = df[df["Status"] == status]["Life expectancy"].dropna()
        ax.hist(subset, bins=20, edgecolor="white",
                color="#e74c3c" if status == "Developing" else "#2ecc71")
        ax.set_title(f"{status} ({len(subset)} zapisa)")
        ax.set_xlabel("Životni vek (godine)")
        ax.set_ylabel("Broj")
        mean_val = subset.mean()
        ax.axvline(mean_val, color="black", linestyle="--", label=f"Prosek: {mean_val:.1f}")
        ax.legend()

    fig.suptitle("Razvijene vs. Zemlje u razvoju — životni vek", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_developed_vs_developing.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Razvijene vs. u razvoju → eda_developed_vs_developing.png")


# 6. Scatter plotovi top faktora
def plot_scatter_top_factors(df):
    top_factors = ["Income composition of resources", "Schooling", "Adult Mortality", "HIV/AIDS"]
    top_factors = [c for c in top_factors if c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    colors = {"Developed": "#2ecc71", "Developing": "#e74c3c"}

    for i, col in enumerate(top_factors):
        for status, color in colors.items():
            subset = df[df["Status"] == status] if "Status" in df.columns else df
            axes[i].scatter(subset[col], subset["Life expectancy"],
                            alpha=0.4, s=15, color=color, label=status)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Životni vek")
        axes[i].set_title(f"{col} vs. Životni vek")
        axes[i].legend(fontsize=8)

    fig.suptitle("Najvažniji faktori vs. životni vek", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_scatter_top_factors.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Scatter plotovi → eda_scatter_top_factors.png")


def main():
    print("Učitavam podatke za EDA...\n")
    df = load()

    print(f"Oblik dataseta: {df.shape}")
    print(f"Missing vrednosti:\n{df.isnull().sum()[df.isnull().sum() > 0].to_string()}\n")

    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_top_correlations(df)
    plot_boxplots(df)
    plot_status_comparison(df)
    plot_scatter_top_factors(df)

    print(f"\nSvi grafici sačuvani u: results/figures/")


if __name__ == "__main__":
    main()
