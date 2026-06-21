"""
train.py
--------
Treniranje modela za predikciju očekivanog životnog veka.

Spram zahteva projekta ("razvoj modela za predikciju očekivanog
životnog veka") treniramo tri modela:

  - Linear Regression — jednostavan, lako tumačljiv baseline preko
    koeficijenata (korisno za obrazloženje dobijenih rezultata);
  - Random Forest      — ansambl metoda  koja
    obezbeđuje feature importance, neophodnu za "analizu atributa
    koji najviše utiču na predikciju";
  - Gradient Boosting   — ansambl metoda, modeli
    se treniraju sekvencijalno i postepeno smanjuju grešku.

Optimizacija hiperparametara :
  - Random Forest:      RandomizedSearchCV (n_estimators, max_depth,
                         max_features, min_samples_leaf)
  - Gradient Boosting:  RandomizedSearchCV (n_estimators, learning_rate,
                         max_depth)
  - Linear Regression:  bez hiperparametara — koristi se kao baseline

Pretraga hiperparametara se vrši k-fold unakrsnom validacijom  ISKLJUČIVO na train skupu. Validacioni skup se
zatim koristi za poređenje finalnih, već podešenih modela.

Sačuvani modeli (.joblib) koriste se u evaluate.py (poređenje
performansi i feature importance) i u predict.py (predikcija za
pojedinačni primer).
"""

import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_squared_error
import numpy as np

BASE_DIR  = Path(__file__).resolve().parent.parent
PROC_DIR  = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS     = 5


def load_data():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").squeeze()
    X_val   = pd.read_csv(PROC_DIR / "X_val.csv")
    y_val   = pd.read_csv(PROC_DIR / "y_val.csv").squeeze()
    X_test  = pd.read_csv(PROC_DIR / "X_test.csv")
    y_test  = pd.read_csv(PROC_DIR / "y_test.csv").squeeze()
    return X_train, X_val, X_test, y_train, y_val, y_test


# Prostori za pretragu hiperparametara
RF_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [5, 10, 15, None],
    "max_features": ["sqrt", "log2", None],
    "min_samples_leaf": [1, 2, 4],
}

GB_PARAM_DIST = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [2, 3, 4, 5],
}


def tune_random_forest(X_train, y_train):
    """RandomizedSearchCV za Random Forest """
    print("\n▶ Podešavanje hiperparametara: random_forest (RandomizedSearchCV)")
    search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE),
        param_distributions=RF_PARAM_DIST,
        n_iter=15,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"   Najbolji parametri: {search.best_params_}")
    print(f"   Najbolji CV RMSE: {-search.best_score_:.4f}")
    return search.best_estimator_


def tune_gradient_boosting(X_train, y_train):
    """RandomizedSearchCV za Gradient Boosting """
    print("\n▶ Podešavanje hiperparametara: gradient_boosting (RandomizedSearchCV)")
    search = RandomizedSearchCV(
        estimator=GradientBoostingRegressor(random_state=RANDOM_STATE),
        param_distributions=GB_PARAM_DIST,
        n_iter=15,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"   Najbolji parametri: {search.best_params_}")
    print(f"   Najbolji CV RMSE: {-search.best_score_:.4f}")
    return search.best_estimator_


def build_models(X_train, y_train):
    """Trenira sve modele: Linear Regression bez podešavanja (baseline),
    Random Forest i Gradient Boosting sa podešenim hiperparametrima
    (cross-validation na train skupu)."""
    models = {}

    print("▶ Treniram: linear_regression (baseline, bez hiperparametara)")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["linear_regression"] = lr

    models["random_forest"] = tune_random_forest(X_train, y_train)
    models["gradient_boosting"] = tune_gradient_boosting(X_train, y_train)

    return models


def evaluate_on_validation(models, X_val, y_val):
    """Evaluacija na validacionom skupu — izbor najboljeg modela
   """
    results = {}
    print("\n── Evaluacija na validacionom skupu ──────────────────────")
    for name, model in models.items():
        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        results[name] = rmse
        print(f"   {name:20s}  Validation RMSE: {rmse:.4f}")
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        print(f"   Sačuvan: models/{name}.joblib")
    return results


def pick_best(results):
    """Bira model sa najmanjim RMSE na validacionom skupu i čuva ga
    kao best_model. Test skup se koristi tek u evaluate.py — nakon
    izbora modela """
    best_name = min(results, key=lambda n: results[n])
    print(f"\n★  Najbolji model (validation RMSE): {best_name}  "
          f"(RMSE = {results[best_name]:.4f})")
    model = joblib.load(MODEL_DIR / f"{best_name}.joblib")
    joblib.dump(model, MODEL_DIR / "best_model.joblib")
    print("   Sačuvan kao: models/best_model.joblib")
    return best_name


def main():
    print("Učitavam podatke...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    print(f"Train skup: {X_train.shape}, Validation skup: {X_val.shape}, Test skup: {X_test.shape}")

    models = build_models(X_train, y_train)
    results = evaluate_on_validation(models, X_val, y_val)
    pick_best(results)

    print("\nTreniranje završeno!")


if __name__ == "__main__":
    main()
