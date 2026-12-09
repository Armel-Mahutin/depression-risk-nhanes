# Depression screening risk · NHANES machine learning project (version 2)

An end-to-end machine learning project, from public survey data to a deployed **REST API** (FastAPI) and an interactive **web app** (Streamlit). It estimates the probability of a positive PHQ-2 depression screen from socio-demographic, lifestyle and health answers, **without any question on mood**. Each estimate comes with the factors that weigh most in it. The model is survey-weighted, temporally validated and audited for fairness. Reported following TRIPOD+AI.

> **Educational project.** The estimate is not a diagnosis and does not replace a health professional. If you feel low or hopeless, please contact a doctor or a helpline (France: 3114).

**Live demo**: [depression-risk-kanhonou.streamlit.app](https://depression-risk-kanhonou.streamlit.app) · **API docs**: [depression-risk-api.onrender.com/docs](https://depression-risk-api.onrender.com/docs) (free tier: the API may take about a minute to wake up)

## Intended use

Flag people at higher risk of depressive symptoms **in data where mood is not measured** (surveys without a mental-health module, routine records), so that a validated questionnaire can be offered to them. For a person who can answer for themselves, the two PHQ-2 questions remain the recommended first screen: this model does not replace them.

## Data

- **Source**: `NHANESraw` from the R package `NHANES` (ProjectMOSAIC): the **real participants** of the US National Health and Nutrition Examination Survey, cycles 2009-2010 and 2011-2012, with survey weights and design variables (strata, PSU). `extraire nhanesraw.R` rebuilds `nhanesraw.csv`.
- **Why not the `NHANES` table used in version 1**: it is a resampled version (6,673 rows for 4,272 people), so some people were counted several times in the test set.
- **Population**: 10,503 adults aged 18+ who answered both PHQ-2 items.
- **Outcome**: positive PHQ-2 screen, score ≥ 3 over the past two weeks (Kroenke et al., 2003). NHANESraw merges "more than half the days" (2) and "nearly every day" (3) into one level: the primary analysis scores it 2 (a positive screen is then certain), a sensitivity analysis scores it 3. Survey-weighted prevalence: **6.8%**.
- **Weights**: the PHQ is asked in the mobile examination centre, so MEC weights apply; the 4-year weight is the 2-year weight divided by 2 (NCHS guidelines).
- **Predictors** (16): age, sex, education, marital status, income-to-poverty ratio, housing, employment, BMI, physical activity, sleep duration, sleep trouble, smoking, alcohol, self-rated health, days of poor physical health, diabetes. Ethnicity is **not** a predictor; it is used only to audit fairness. Mood items are excluded to avoid leakage.

## Methods

- **Temporal validation (TRIPOD type 2b)**: development on 2009-2010 (5,565 adults), validation on 2011-2012 (4,938 adults, 392 cases), never used before the final evaluation.
- **Candidates**: logistic regression with linear terms, logistic regression with spline terms, gradient boosting. Missing values: median or most frequent value plus missing-value indicators. All models are fitted with survey weights.
- **Tuning and choice on the development data only** (5-fold cross-validation, weighted log loss for tuning). Pre-stated rule: keep the simplest model unless a more complex one gains ≥ 0.01 in AUC. Result: splines gained 0.005, boosting lost 0.010, so the **linear logistic regression** was kept (C = 0.3).
- **Screening threshold**: set on development out-of-fold predictions for 80% weighted sensitivity.
- **All performance measures are survey-weighted**, with 95% CIs from a Rao-Wu bootstrap of PSUs within strata (500 replicates), which respects the survey design.
- **Benchmarks** on the same validation data: age + sex; self-rated health alone; age + sex + self-rated health.
- **Decision curve** (net benefit) and **fairness audit** by sex and ethnicity, weighted, with CIs.
- **Deployed model**: the same specification refitted on both cycles; threshold from pooled out-of-fold predictions.

## Results (temporal validation, 2011-2012, survey-weighted)

| Measure | Estimate (95% CI) |
|---|---|
| ROC AUC | **0.78** (0.74 – 0.83) |
| Calibration slope | 0.88 (0.76 – 1.02) |
| Calibration intercept | 0.03 (−0.16 – 0.20) |
| Observed / expected | 1.02 (0.87 – 1.17) |
| Scaled Brier score | 0.10 (0.07 – 0.13) |
| Sensitivity / specificity at threshold | 0.76 (0.66 – 0.84) / 0.64 (0.60 – 0.67) |
| PPV / NPV | 0.13 (0.10 – 0.16) / 0.97 (0.96 – 0.98) |
| Share screened positive | 0.39 (0.35 – 0.43) |
| AUC gain over age + sex + self-rated health (0.71) | +0.075 (0.04 – 0.10) |
| AUC with "Most" scored 3 (sensitivity analysis) | 0.77 (0.72 – 0.80) |

![Performance](performance.png)
![Importance](importance.png)

**Reading.** The model discriminates moderately well on a survey cycle it never saw and is well calibrated on average (slope slightly below 1: predictions a little too spread out). Self-rated health, sleep trouble and days of poor physical health carry most of the signal. Because a positive screen is rare (6.8%), only 13% of people flagged screen positive; the value of the model is mostly to rule out (NPV 0.97) and to target the short questionnaire. The decision curve shows a higher net benefit than "screen everyone" at every threshold from 2% to 30%, and than "screen no one" throughout.

**Fairness.** Discrimination is similar across groups (AUC 0.75 to 0.79), but calibration is not:

| Group | Cases | AUC | Observed / expected (95% CI) | Sensitivity (95% CI) |
|---|---|---|---|---|
| Women | 232 | 0.79 | 1.00 (0.83 – 1.15) | 0.82 (0.74 – 0.90) |
| Men | 160 | 0.75 | 1.06 (0.86 – 1.26) | 0.67 (0.54 – 0.79) |
| White | 146 | 0.78 | 1.06 (0.84 – 1.23) | 0.73 (0.55 – 0.86) |
| Black | 105 | 0.76 | 0.90 (0.69 – 1.06) | 0.80 (0.73 – 0.89) |
| Mexican American | 23 | 0.76 | **0.59 (0.30 – 0.81)** | 0.89 (0.66 – 1.00) |
| Other Hispanic | 68 | 0.79 | **1.49 (1.04 – 1.95)** | 0.84 (0.56 – 0.95) |
| Other | 50 | 0.76 | 1.01 (0.73 – 1.41) | 0.69 (0.54 – 0.83) |

Risk is overestimated for Mexican American adults and underestimated for other Hispanic adults, and the screen misses more men than women. Any use beyond research would need group-wise recalibration and a new validation.

## Limitations

Cross-sectional data, so associations are not causal. US population (2009-2012): transportability to other settings (France, West Africa) is unknown and must be tested before any use there. The outcome is a screening result, not a clinical diagnosis. The PHQ-2 scoring is bounded because of the merged answer level (both bounds reported). Single imputation of missing values. Version 2 changes the outcome, so its figures are not comparable with version 1.

## Project structure

```
features.py            feature definitions and outcome, shared by training, API and app
train.py               development, temporal validation, fairness, figures, deployed model
predict.py             loading the model, prediction and explanations
main.py                FastAPI REST API (/predict, /model-info, /health)
app.py                 Streamlit web app (French / English)
extraire nhanesraw.R   rebuilds nhanesraw.csv from the R package NHANES
nhanesraw.csv          analysis data (adults, NHANES 2009-2012)
model.b64              trained model (base64 text) · metadata.json: metrics and settings
testapi.py             API tests (pytest)
Dockerfile             API container (deployed on Render)
```

## Run locally

```bash
pip install -r requirements.txt
python train.py                      # retrain and revalidate (about 6 minutes)
uvicorn main:app --reload            # API on http://127.0.0.1:8000/docs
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
