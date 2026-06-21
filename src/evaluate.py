"""
evaluate.py
-----------
Evaluacija modela na test skupu ("prikaz performansi modela") i
analiza atributa koji najviše utiču na predikciju ("feature
importance"), u skladu sa očekivanim izlazima projekta.
 
Test skup se koristi tek nakon izbora modela i podešavanja
hiperparametara.
 
Metrike:
  - MAE  — srednja apsolutna greška, u istim jedinicama kao target;
  - MSE  — srednja kvadratna greška, naglašava velika odstupanja;
  - RMSE — koren MSE, u istim jedinicama kao ciljna promenljiva
           (godine), korišćen kao primarni kriterijum;
  - R²   — koliko model objašnjava varijansu životnog veka.
"""
 
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
 
BASE_DIR    = Path(__file__).resolve().parent.parent
PROC_DIR    = BASE_DIR / "data" / "processed"
MODEL_DIR   = BASE_DIR / "models"
FIG_DIR     = BASE_DIR / "results" / "figures"
METRICS_DIR = BASE_DIR / "results" / "metrics"
 
FIG_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
 
sns.set_theme(style="whitegrid")
 
MODEL_NAMES = ["linear_regression", "random_forest", "gradient_boosting"]
 
 
def load_test():
    X_test = pd.read_csv(PROC_DIR / "X_test.csv")
    y_test = pd.read_csv(PROC_DIR / "y_test.csv").squeeze()
    return X_test, y_test
 
 
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "MAE":  round(mean_absolute_error(y_test, y_pred), 4),
        "MSE":  round(mean_squared_error(y_test, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "R2":   round(r2_score(y_test, y_pred), 4),
    }
 
 
def plot_predictions(model, X_test, y_test, name):
    """Stvarne vs. predviđene vrednosti — provera kvaliteta predikcije."""
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.4, edgecolors="k", linewidths=0.2, color="#3498db")
    lims = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
    ax.plot(lims, lims, "r--", lw=1.5, label="Idealno")
    ax.set_xlabel("Stvarna vrednost")
    ax.set_ylabel("Predikcija")
    ax.set_title(f"{name}")
    ax.legend()
    fig.savefig(FIG_DIR / f"{name}_pred_plot.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
 
 
def plot_metrics_comparison(df_summary):
    """Bar chart poređenja modela po MAE, MSE, RMSE i R²."""
    metrics = ["MAE", "MSE", "RMSE", "R2"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    colors = ["#3498db", "#2ecc71", "#e67e22"]
 
    for ax, metric in zip(axes, metrics):
        bars = ax.bar(range(len(df_summary)), df_summary[metric], color=colors[:len(df_summary)])
        ax.set_xticks(range(len(df_summary)))
        ax.set_xticklabels(df_summary.index, rotation=20, ha="right", fontsize=9)
        ax.set_title(metric, fontweight="bold")
        for bar, val in zip(bars, df_summary[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
 
    fig.suptitle("Poređenje modela", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Poređenje modela → model_comparison.png")
 
 
def plot_feature_importance(X_test, model_name):
    """Feature importance za ansambl modele (Random Forest, Gradient
    Boosting) — identifikacija atributa koji najviše utiču na
    predikciju životnog veka."""
    path = MODEL_DIR / f"{model_name}.joblib"
    if not path.exists():
        return
 
    model = joblib.load(path)
    if not hasattr(model, "feature_importances_"):
        return
 
    importances = model.feature_importances_
    feat_names = X_test.columns.tolist()
 
    fi_df = pd.DataFrame({"feature": feat_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=True).tail(15)
 
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(fi_df["feature"], fi_df["importance"], color="#3498db", edgecolor="white")
    ax.set_title(f"Top 15 najvažnijih atributa — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Važnost (Feature Importance)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{model_name}_feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Feature importance → {model_name}_feature_importance.png")
 
    fi_df.sort_values("importance", ascending=False).to_csv(
        METRICS_DIR / f"{model_name}_feature_importance.csv", index=False
    )
 
 
def main():
    X_test, y_test = load_test()
    print(f"Test skup: {X_test.shape}\n")
 
    rows = []
    for name in MODEL_NAMES:
        path = MODEL_DIR / f"{name}.joblib"
        if not path.exists():
            print(f"[!] {name}.joblib nije pronađen — preskačem.")
            continue
        model = joblib.load(path)
        metrics = evaluate_model(model, X_test, y_test)
        metrics["Model"] = name
        rows.append(metrics)
        print(f"✓ {name:20s}  MAE={metrics['MAE']:.3f}  MSE={metrics['MSE']:.3f}  "
              f"RMSE={metrics['RMSE']:.3f}  R²={metrics['R2']:.4f}")
        plot_predictions(model, X_test, y_test, name)
        pd.DataFrame([metrics]).to_csv(METRICS_DIR / f"{name}_metrics.csv", index=False)
 
    df = pd.DataFrame(rows).set_index("Model")[["MAE", "MSE", "RMSE", "R2"]]
    df.to_csv(METRICS_DIR / "all_models_summary.csv")
    plot_metrics_comparison(df)
 
    print("\n── Poređenje modela ──────────────────────────────────────")
    print(df.to_string())
    # Napomena: ovo je informativno (najniži RMSE na test skupu), a NE
    # bira se ovde finalni model — taj izbor je već napravljen u
    # train.py po validation RMSE, pre nego što je test skup uopšte
    # korišćen. Ako se ova dva ne poklapaju, finalni je onaj iz train.py.
    print(f"\n   Najniži RMSE na test skupu: {df['RMSE'].idxmin()}")
    print(f"   (finalni model je već izabran u train.py po validation RMSE — vidi best_model.joblib)")
 
    print("\nAnaliza važnosti atributa...")
    plot_feature_importance(X_test, "random_forest")
    plot_feature_importance(X_test, "gradient_boosting")
 
 
if __name__ == "__main__":
    main()