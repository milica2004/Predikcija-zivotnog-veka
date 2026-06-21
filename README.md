# 🫀 Life Expectancy Prediction

ML projekat za predikciju životnog veka na osnovu WHO podataka.

## Struktura projekta

```
life-expectancy-project/
├── data/
│   ├── raw/                        ← Ubaci originalni CSV ovde
│   └── processed/                  ← Automatski generiše data_preparation.py
├── docs/
│   └── life-expectancy-project.docx
├── src/
│   ├── data_preparation.py         ← Čišćenje, podela i skaliranje podataka
│   ├── eda.py                      ← Eksplorativna analiza (grafici u results/figures/)
│   ├── train.py                    ← Treniranje modela (Linear Regression, Random Forest, Gradient Boosting)
│   ├── evaluate.py                 ← Metrike, poređenje modela i feature importance
│   ├── feature_selection.py        ← Poređenje svih atributa vs. top 5/10/15 najvažnijih
│   └── predict.py                  ← Predikcija za jednu zemlju (interaktivno ili preko JSON-a)
├── models/                         ← Sačuvani .joblib modeli i scaler
├── results/
│   ├── figures/                    ← EDA i evaluacioni grafici (.png)
│   └── metrics/                    ← CSV fajlovi sa metrikama
├── app/
│   └── app.py                      ← Streamlit web interfejs
├── README.md
└── requirements.txt
```

## Instalacija

```bash
pip install -r requirements.txt
```

## Redosled pokretanja

```bash
# 1. Ubaci CSV u data/raw/life_expectancy.csv, pa:
uv run python src/data_preparation.py

# 2. Eksplorativna analiza podataka (grafici u results/figures/)
uv run python src/eda.py

# 3. Treniraj modele (Linear Regression, Random Forest, Gradient Boosting)
uv run python src/train.py

# 4. Evaluacija — metrike u results/metrics/, grafici u results/figures/
uv run python src/evaluate.py

# 5. Poređenje svih atributa vs. top 5/10/15 najvažnijih
uv run python src/feature_selection.py

# 6. Pokreni web aplikaciju
uv run streamlit run app/app.py

# Bonus: ručno testiranje jedne predikcije (interaktivno ili JSON)
uv run python src/predict.py
uv run python src/predict.py '{"GDP": 5000, "Schooling": 12, ...}'
```

## Outputs

| Folder | Sadržaj |
|--------|---------|
| `models/` | `.joblib` fajlovi za svaki model + `best_model.joblib` + `scaler.joblib` |
| `results/figures/` | EDA grafici, scatter grafici (stvarno vs. predviđeno), feature importance, poređenje modela |
| `results/metrics/` | CSV metrike po modelu, `all_models_summary.csv`, `feature_selection_comparison.csv` |
