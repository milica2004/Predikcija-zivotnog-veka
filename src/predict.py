"""
predict.py
----------
Pomoćna skripta koja demonstrira praktičnu upotrebljivost izabranog
modela (best_model.joblib, biran u train.py po RMSE na test skupu) —
učitava model i pravi predikciju životnog veka za jedan primer koji
uneseš ručno ili prosledis kao JSON.
 
Pokretanje (interaktivno):
    python src/predict.py
 
Pokretanje sa JSON argumentom:
    python src/predict.py '{"Adult Mortality": 150, "GDP": 5000, ...}'
"""
 
import sys
import json
import joblib
import pandas as pd
from pathlib import Path
 
BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
PROC_DIR  = BASE_DIR / "data" / "processed"
 
 
def load_model():
    path = MODEL_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("best_model.joblib nije pronađen. Pokreni train.py prvo.")
    return joblib.load(path)
 
 
def get_feature_names() -> list:
    """Vraća listu feature kolona iz train skupa."""
    path = PROC_DIR / "X_train.csv"
    if not path.exists():
        raise FileNotFoundError("X_train.csv nije pronađen. Pokreni data_preparation.py prvo.")
    return pd.read_csv(path, nrows=0).columns.tolist()
 
 
def get_feature_medians() -> dict:
    """
    Vraća medijanu svake kolone iz NESKALIRANOG train skupa
    (X_train_raw.csv). Koristi se za popunjavanje feature-a koje
    korisnik nije uneo — medijana je realna, tipična vrednost za tu
    kolonu, za razliku od 0, koji bi za većinu atributa (GDP, Adult
    Mortality, Schooling...) predstavljao ekstremnu i nerealnu
    vrednost i mogao bi znatno iskriviti predikciju.
    """
    path = PROC_DIR / "X_train_raw.csv"
    if not path.exists():
        raise FileNotFoundError("X_train_raw.csv nije pronađen. Pokreni data_preparation.py prvo.")
    df_raw = pd.read_csv(path)
    return df_raw.median(numeric_only=True).to_dict()
 
 
def predict(input_dict: dict) -> float:
    model = load_model()
    features = get_feature_names()
    medians = get_feature_medians()
 
    # Nedostajuće feature-e popunjavamo medijanom train skupa, ne
    # nulom — nula bi za većinu kolona bila nerealna vrednost (npr.
    # GDP=0 ili Schooling=0) i mogla bi znatno iskriviti predikciju.
    row = {f: input_dict.get(f, medians.get(f, 0)) for f in features}
    X = pd.DataFrame([row])
 
    # Primeni isti StandardScaler kao u treningu 
    scaler_path = MODEL_DIR / "scaler.joblib"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        X = pd.DataFrame(scaler.transform(X), columns=X.columns)
 
    pred = model.predict(X)[0]
    return round(float(pred), 2)
 
 
def interactive_mode(features: list, medians: dict) -> dict:
    print("Unesi vrednosti feature-a (Enter = medijana iz train skupa):\n")
    data = {}
    for feat in features:
        med = medians.get(feat, 0)
        val = input(f"  {feat} [medijana: {med}]: ").strip()
        try:
            data[feat] = float(val) if val else med
        except ValueError:
            data[feat] = val if val else med
    return data
 
 
def main():
    features = get_feature_names()
    medians = get_feature_medians()
 
    if len(sys.argv) > 1:
        # JSON prosleđen kao argument
        try:
            input_dict = json.loads(sys.argv[1])
        except json.JSONDecodeError:
            print("Greška: neispravan JSON argument.")
            sys.exit(1)
    else:
        input_dict = interactive_mode(features, medians)
 
    result = predict(input_dict)
    print(f"\n📊 Predviđeni životni vek: {result} godina")
 
 
if __name__ == "__main__":
    main()