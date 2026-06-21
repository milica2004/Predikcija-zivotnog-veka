"""
data_preparation.py
-------------------
Čišćenje podataka i podela na train/validation/test skupove
(Termin 1: "Train, validation i test skup", primer dobre prakse
70/15/15 ili 80/10/10).
"""
 
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
 
BASE_DIR    = Path(__file__).resolve().parent.parent
RAW_DIR     = BASE_DIR / "data" / "raw"
PROC_DIR    = BASE_DIR / "data" / "processed"
MODEL_DIR   = BASE_DIR / "models"
PROC_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
 
TARGET_COL   = "Life expectancy "
TEST_SIZE    = 0.15   
VAL_SIZE     = 0.15
RANDOM_STATE = 42
 
 
def load_raw(filename: str = "life_expectancy.csv") -> pd.DataFrame:
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"CSV nije pronađen: {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    print(f"[1/6] Učitano {df.shape[0]} redova, {df.shape[1]} kolona.")
    return df
 
 
def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Ukloni duplikate
    before = len(df)
    df = df.drop_duplicates()
    print(f"[2/6] Uklonjeno {before - len(df)} duplikata.")
 
    # Izbaci redove gde fali ciljna promenljiva (Life expectancy).
    # Ovo NE sme da se popuni medijanom kao ostale kolone — time bismo
    # izmislili "tačan odgovor" na osnovu kog model i uči i kasnije
    # biva evaluiran, što kvari i trening i metrike (cirkularnost).
    before_target = len(df)
    df = df.dropna(subset=["Life expectancy"])
    print(f"      Uklonjeno {before_target - len(df)} redova sa nedostajućom ciljnom promenljivom.")
 
    # Izbaci Country kolonu iz treninga (193 kategorije — previše šuma)
    if "Country" in df.columns:
        df = df.drop(columns=["Country"])
        print("[3/6] Kolona 'Country' uklonjena iz treninga.")
 
    return df
 
 
def fill_missing(df_train, df_val, df_test):
    """
    Popunjavanje nedostajućih vrednosti — numeričke medijanom,
    kategoričke modom. Medijana/moda se računa ISKLJUČIVO na train
    skupu i ista vrednost se zatim primenjuje na
    validation i test skup, kako train skup ne bi "video" informacije
    iz preostala dva skupa.
    """
    missing_before = (
        df_train.isnull().sum().sum()
        + df_val.isnull().sum().sum()
        + df_test.isnull().sum().sum()
    )
 
    num_cols = df_train.select_dtypes(include="number").columns
    cat_cols = df_train.select_dtypes(exclude="number").columns
 
    for col in num_cols:
        median_val = df_train[col].median()
        df_train[col] = df_train[col].fillna(median_val)
        df_val[col]   = df_val[col].fillna(median_val)
        df_test[col]  = df_test[col].fillna(median_val)
 
    for col in cat_cols:
        mode_val = df_train[col].mode()[0]
        df_train[col] = df_train[col].fillna(mode_val)
        df_val[col]   = df_val[col].fillna(mode_val)
        df_test[col]  = df_test[col].fillna(mode_val)
 
    missing_after = (
        df_train.isnull().sum().sum()
        + df_val.isnull().sum().sum()
        + df_test.isnull().sum().sum()
    )
    print(f"[5/6] Popunjeno {missing_before - missing_after} missing vrednosti "
          f"(medijana/moda izračunata samo na train skupu).")
    return df_train, df_val, df_test
 
 
def split_raw(df: pd.DataFrame):
    """
    Podela na train/validation/test (70/15/15) PRE popunjavanja
    nedostajućih vrednosti i pre enkodiranja — sprečava curenje
    informacija, jer medijana/moda i
    one-hot kategorije ne smeju biti "viđene" iz val/test skupa.
    """
    X_train_val, X_test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    val_fraction_of_remainder = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val = train_test_split(
        X_train_val, test_size=val_fraction_of_remainder, random_state=RANDOM_STATE
    )
 
    print(f"[4/6] Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    return (X_train.reset_index(drop=True),
            X_val.reset_index(drop=True),
            X_test.reset_index(drop=True))
 
 
def encode(df_train, df_val, df_test):
    """
    One-hot encoding kategoričkih kolona. Kategorije (npr. Status)
    se određuju na osnovu train skupa, a iste kolone se primenjuju
    na val/test kako bi sve tri tabele imale identičan skup atributa.
    """
    target = None
    for col in df_train.columns:
        if col.strip().lower() == "life expectancy":
            target = col
            break
    if target is None:
        raise ValueError(f"Ciljna kolona nije pronađena. Kolone: {list(df_train.columns)}")
 
    cat_cols = df_train.select_dtypes(exclude="number").columns.tolist()
 
    df_train_enc = pd.get_dummies(df_train, columns=cat_cols, drop_first=True)
    df_val_enc   = pd.get_dummies(df_val,   columns=cat_cols, drop_first=True)
    df_test_enc  = pd.get_dummies(df_test,  columns=cat_cols, drop_first=True)
 
    # Poravnaj kolone (val/test mogu da nemaju neku retku kategoriju)
    df_val_enc  = df_val_enc.reindex(columns=df_train_enc.columns, fill_value=0)
    df_test_enc = df_test_enc.reindex(columns=df_train_enc.columns, fill_value=0)
 
    # pd.get_dummies vraća bool (True/False) kolone u novijim verzijama
    # pandas-a; pretvaramo ih u int (0/1) da bi se ponašale kao prave
    # numeričke binarne kolone (npr. u describe() statistici i u app.py).
    new_cols = [c for c in df_train_enc.columns if c not in df_train.columns]
    for c in new_cols:
        df_train_enc[c] = df_train_enc[c].astype(int)
        df_val_enc[c]   = df_val_enc[c].astype(int)
        df_test_enc[c]  = df_test_enc[c].astype(int)
 
    print(f"[6/6] One-hot encoding završen. Oblik train skupa: {df_train_enc.shape}")
 
    X_train, y_train = df_train_enc.drop(columns=[target]), df_train_enc[target]
    X_val,   y_val   = df_val_enc.drop(columns=[target]),   df_val_enc[target]
    X_test,  y_test  = df_test_enc.drop(columns=[target]),  df_test_enc[target]
 
    return X_train, X_val, X_test, y_train, y_val, y_test
 
 
def scale_features(X_train, X_val, X_test):
    """
    Standardizacija atributa (Z-score). Scaler se fituje SAMO na train skupu i čuva se na
    disk radi konzistentne primene u predict.py.
    """
    scaler = StandardScaler()
 
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=X_val.columns,
        index=X_val.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
 
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    print("[7/7] Atributi standardizovani (StandardScaler, fit na train). Sačuvan: models/scaler.joblib")
 
    return X_train_scaled, X_val_scaled, X_test_scaled
 
 
def main():
    df = load_raw()
    df = clean(df)
 
    # Podela PRE popunjavanja missing vrednosti i enkodiranja —
    
    df_train, df_val, df_test = split_raw(df)
    df_train, df_val, df_test = fill_missing(df_train, df_val, df_test)
 
    X_train, X_val, X_test, y_train, y_val, y_test = encode(df_train, df_val, df_test)
 
    # Sačuvaj neskalirane vrednosti train skupa — koriste se u app.py
    # za prikaz realnih opsega (min/max/medijana) u UI formi.
    X_train.to_csv(PROC_DIR / "X_train_raw.csv", index=False)
 
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)
 
    X_train.to_csv(PROC_DIR / "X_train.csv", index=False)
    X_val.to_csv(PROC_DIR   / "X_val.csv",   index=False)
    X_test.to_csv(PROC_DIR  / "X_test.csv",  index=False)
    y_train.to_csv(PROC_DIR / "y_train.csv", index=False)
    y_val.to_csv(PROC_DIR   / "y_val.csv",   index=False)
    y_test.to_csv(PROC_DIR  / "y_test.csv",  index=False)
    print(f"\nSačuvano u: {PROC_DIR}")
 
 
if __name__ == "__main__":
    main()