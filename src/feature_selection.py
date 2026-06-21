"""
feature_selection.py
--------------------
Poređenje modela sa svim atributima vs. samo najbitnijim.
Koristi feature importance iz već istreniranog best_model-a
(mora biti Random Forest ili Gradient Boosting).
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR    = Path(__file__).resolve().parent.parent
PROC_DIR    = BASE_DIR / "data" / "processed"
MODEL_DIR   = BASE_DIR / "models"
FIG_DIR     = BASE_DIR / "results" / "figures"
METRICS_DIR = BASE_DIR / "results" / "metrics"

FIG_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

TOP_N_VALUES = [5, 10, 15]  # koliko top atributa isprobavamo


def load_data():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    X_val   = pd.read_csv(PROC_DIR / "X_val.csv")
    X_test  = pd.read_csv(PROC_DIR / "X_test.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").squeeze()
    y_val   = pd.read_csv(PROC_DIR / "y_val.csv").squeeze()
    y_test  = pd.read_csv(PROC_DIR / "y_test.csv").squeeze()
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_top_features(model, feature_names: list, n: int) -> list:
    """Vraća top N atributa po feature importance."""
    if not hasattr(model, "feature_importances_"):
        raise ValueError("Model nema feature_importances_. Koristi RF ili GB.")
    fi = pd.Series(model.feature_importances_, index=feature_names)
    return fi.nlargest(n).index.tolist()


def compute_metrics(model, X, y) -> dict:
    y_pred = model.predict(X)
    return {
        "MAE":  round(mean_absolute_error(y, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y, y_pred)), 4),
        "R2":   round(r2_score(y, y_pred), 4),
    }


def retrain_and_evaluate(base_model, X_train, y_train, X_val, y_val, X_test, y_test, features):
    """
    Trenira isti tip modela sa istim hiperparametrima,
    ali samo na zadatim feature-ima.
    Validacioni skup — izbor, test skup — finalna procena.
    """
    # Kloniraj model sa istim parametrima
    new_model = base_model.__class__(**base_model.get_params())
    new_model.fit(X_train[features], y_train)

    val_metrics  = compute_metrics(new_model, X_val[features],  y_val)
    test_metrics = compute_metrics(new_model, X_test[features], y_test)
    return val_metrics, test_metrics


def plot_comparison(results_df: pd.DataFrame):
    """
    Bar chart — RMSE i R² za svaku varijantu (svi atributi, top 5, 10, 15).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric in zip(axes, ["RMSE", "R2"]):
        bars = ax.bar(results_df["Varijanta"], results_df[f"Test {metric}"],
                      color=["#3498db", "#2ecc71", "#e67e22", "#e74c3c"][:len(results_df)],
                      edgecolor="white")
        ax.set_title(f"Test {metric}", fontweight="bold")
        ax.set_xlabel("Varijanta")
        ax.set_ylabel(metric)
        for bar, val in zip(bars, results_df[f"Test {metric}"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Svi atributi vs. najbitniji atributi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_selection_comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("✓ Poređenje → feature_selection_comparison.png")


def main():
    print("Učitavam podatke i model...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    best_model = joblib.load(MODEL_DIR / "best_model.joblib")
    all_features = X_train.columns.tolist()

    rows = []

    # 1. Baseline — svi atributi (već istreniran model)
    val_m  = compute_metrics(best_model, X_val,  y_val)
    test_m = compute_metrics(best_model, X_test, y_test)
    rows.append({
        "Varijanta":   f"Svi ({len(all_features)})",
        "Val RMSE":    val_m["RMSE"],  "Val R2":    val_m["R2"],
        "Test RMSE":   test_m["RMSE"], "Test R2":   test_m["R2"],
    })
    print(f"Svi atributi ({len(all_features)})  —  "
          f"Val RMSE: {val_m['RMSE']:.4f}  Test RMSE: {test_m['RMSE']:.4f}")

    # 2. Top N varijante
    for n in TOP_N_VALUES:
        top_feats = get_top_features(best_model, all_features, n)
        val_m, test_m = retrain_and_evaluate(
            best_model, X_train, y_train, X_val, y_val, X_test, y_test, top_feats
        )
        rows.append({
            "Varijanta":   f"Top {n}",
            "Val RMSE":    val_m["RMSE"],  "Val R2":    val_m["R2"],
            "Test RMSE":   test_m["RMSE"], "Test R2":   test_m["R2"],
        })
        print(f"Top {n:2d} atributa          —  "
              f"Val RMSE: {val_m['RMSE']:.4f}  Test RMSE: {test_m['RMSE']:.4f}")

        # Sačuvaj koje atribute koristimo
        pd.Series(top_feats).to_csv(
            METRICS_DIR / f"top_{n}_features.csv", index=False, header=["feature"]
        )

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "feature_selection_comparison.csv", index=False)
    print("\n── Rezultati ─────────────────────────────────────────────")
    print(df.to_string(index=False))

    best_row = df.loc[df["Test RMSE"].idxmin()]
    print(f"\n★  Najbolja varijanta (Test RMSE): {best_row['Varijanta']}")

    plot_comparison(df)


if __name__ == "__main__":
    main()