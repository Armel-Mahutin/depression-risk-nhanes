# Depression risk screening · NHANES machine learning project

An end-to-end machine learning project, from public survey data to a deployed **REST API** (FastAPI) and an interactive **web app** (Streamlit). It estimates the risk of depressive symptoms from socio-demographic and lifestyle answers. Each estimate comes with the factors that weigh most in it, and the model is audited for fairness.

> **Educational project.** The estimate is not a diagnosis and does not replace a health professional. If you feel low or hopeless, please contact a doctor or a helpline (France: 3114).

**Live demo**: `https://<your-app>.streamlit.app` · **API docs**: `https://<your-space>.hf.space/docs`

## Question

Can routinely collected socio-demographic, lifestyle and self-rated health information identify adults at higher risk of depressive symptoms, as a first step before a validated questionnaire such as the PHQ-9?

## Data

- **Source**: US National Health and Nutrition Examination Survey (NHANES) 2009-2012, as distributed in the R package `NHANES` (resampled to be representative of the US population). To retrain, export it to `data/nhanes.csv` (in R: `install.packages("NHANES"); write.csv(NHANES::NHANES, "data/nhanes.csv", row.names = FALSE)`).
- **Population**: adults aged 18+ who answered the depression item: 6,673 rows, 4,272 participants.
- **Outcome**: feeling down, depressed or hopeless on *several days or more* in the past two weeks (PHQ-9 item 2). Prevalence: 21.4%.
- **Predictors** (16): age, sex, education, marital status, income-to-poverty ratio, housing, employment, BMI, physical activity, sleep duration, sleep trouble, smoking, alcohol, self-rated health, days of poor physical health, diabetes.
- Ethnicity is **not** used as a predictor. It is used only to audit fairness.
- Items that are part of the depression construct itself (loss of interest, days of poor mental health) are excluded to avoid leakage.

## Methods

- Preprocessing: median / most-frequent imputation, one-hot encoding, scaling (scikit-learn pipelines shared by training, API and app).
- **Leakage control**: the dataset contains repeated rows for some participants, so every split is grouped by participant ID (`GroupShuffleSplit`, `StratifiedGroupKFold`).
- Candidates: penalised logistic regression vs histogram gradient boosting, compared by 5-fold grouped cross-validation. The interpretable model is kept unless boosting gains at least 0.01 AUC.
- Screening threshold chosen on cross-validated predictions to reach **80% sensitivity**.
- Explanations: for each person, the change in log-odds when one answer is replaced by the typical value (median or most frequent category).
- Evaluation on a held-out 20% test set: discrimination, calibration, performance at threshold, permutation importance, subgroup analysis by sex and ethnicity.

## Results (held-out test set)

| Metric | Value |
|---|---|
| Selected model | Logistic regression (CV AUC 0.716 vs 0.681 for gradient boosting) |
| ROC AUC | 0.727 |
| PR AUC | 0.437 (prevalence 0.21) |
| Brier score | 0.148 |
| Sensitivity / specificity at threshold | 0.82 / 0.48 |
| PPV / NPV | 0.30 / 0.91 |

The most influential predictors are self-rated health, marital status, age, income and days of poor physical health. Discrimination is similar for women and men (AUC 0.72 vs 0.72), but sensitivity at the common threshold is higher in women (0.90 vs 0.71). Across ethnic groups, AUC ranges from 0.64 to 0.78. Some groups are small, so these figures are uncertain, and they argue for group-specific checks before any real use.

![Performance](reports/performance.png)
![Importance](reports/importance.png)

**Interpretation.** With moderate discrimination and a high NPV, the model suits a first, low-cost triage step: it can rule out low-risk profiles and direct others towards a validated questionnaire. It cannot replace that questionnaire.

## Limitations

Cross-sectional data, so associations are not causal. The data come from the US population (2009-2012) and are resampled; transportability to other settings (France, West Africa) is unknown. The outcome is a single PHQ-9 item, not a clinical diagnosis. Survey weights are not used.

## Project structure

```
deprisk/features.py   feature definitions shared by training, API and app
deprisk/predict.py    loading the model, prediction and explanations
train.py              training, evaluation, fairness audit, figures
api/main.py           FastAPI REST API (/predict, /model-info, /health)
app.py                Streamlit web app (French / English)
model/                trained model (base64 text) and metadata
reports/              figures
tests/                API tests (pytest)
Dockerfile            API container (Hugging Face Spaces / Render)
```

## Run locally

```bash
pip install -r requirements.txt
python train.py                      # retrain (optional, the model is included)
uvicorn api.main:app --reload        # API on http://127.0.0.1:8000/docs
streamlit run app.py                 # web app on http://localhost:8501
pytest                               # tests
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"Age": 34, "Gender": "female", "Work": "Looking", "PhysActive": "No", "SleepTrouble": "Yes", "HealthGen": "Fair"}'
```

## Author

Armel Mahutin KANHONOU · Epidemiologist and health data scientist · [Portfolio](https://armel-mahutin.github.io/?lang=en) · [LinkedIn](https://www.linkedin.com/in/armelkanhonou) · ORCID 0009-0005-1764-1327
