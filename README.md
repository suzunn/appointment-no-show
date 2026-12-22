# Hospital appointment no-show prediction

Ranks upcoming hospital appointments by how likely the patient is not to show up. Team entry for the DataLeague 2026 no-show competition on Kaggle, scored by PR-AUC.

## Data

Synthetic competition data, not included here:

| File | Rows | Content |
|---|---:|---|
| `appointments_train.csv` | 200,000 | appointment, booking and SMS details, no-show label |
| `appointments_test.csv` | 80,000 | same fields, no label |
| `patients.csv` | 30,000 | age, sex, chronic conditions, past no-show rate |
| `clinics.csv` | 36 | specialty, capacity, base waiting time |

23.9% of training appointments are no-shows, so a random ranking scores about 0.24 PR-AUC.

## Method

- **Validation by time.** Models train on appointments before 15 September 2025 (168,162 rows) and are checked on later ones (31,838 rows), because the test period also lies in the future.
- **Patient history without leakage.** Previous no-show rate, last outcome and recent trend use only the patient's earlier appointments.
- **Features.** 68 in total: lead time, SMS timing, distance, clinic load, patient history and interactions. The strongest one is "new appointment × lead time".
- **Models.** LightGBM, CatBoost, ExtraTrees, HistGradientBoosting, a weighted blend and a logistic-regression stack.

## Results

PR-AUC on the time-based validation period, 68 features:

| Model | PR-AUC |
|---|---:|
| **CatBoost** | **0.4925** |
| Stacking, 5 models | 0.4924 |
| Blend, CatBoost + LightGBM | 0.4916 |
| LightGBM, second seed | 0.4882 |
| HistGradientBoosting | 0.4878 |
| LightGBM | 0.4876 |
| ExtraTrees | 0.4790 |

The best logged public leaderboard score is **0.5157**, from a LightGBM tuned with Optuna on an earlier 42-feature version (0.4985 out-of-fold). That code is not in the current notebook; its score appears in the logs as `REF_optuna_lgb`. The logs also list a team AutoGluon run (`REF_autogluon_L2`, 0.5183 out-of-fold), which is not in this repo either. Out-of-fold scores use a different validation scheme, so they are not comparable with the table above.

In the time-based comparison, blending and stacking did not improve on CatBoost alone.

## Run it

Place the four competition files in `data/`, then:

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

`pipeline.ipynb` builds the features, trains the models and writes submissions. `scoreboard.ipynb` collects the logged experiments. Open both from the `notebooks/` folder, since their paths are relative.

## Structure

```
notebooks/pipeline.ipynb     features, models, stacking, submissions
notebooks/scoreboard.ipynb   summary of all logged experiments
leaderboards/                experiment logs, one CSV per run
```

## Limitations

- Average no-show rates per specialty are computed on the full training file, including the validation period, so validation scores may be slightly optimistic.
- The models are tuned for ranking. Their outputs are not calibrated probabilities.

## Stack

Python, pandas, LightGBM, CatBoost, scikit-learn

## My role

Team lead; wrote most of the modelling code. This was a team entry.

---

## Türkçe özet

Hastane randevusuna gelmeme olasılığını tahmin eden, DataLeague 2026 yarışması için ekipçe hazırlanan çalışma. Doğrulama tarihe göre yapıldı, hasta geçmişi yalnızca önceki randevulardan hesaplandı. En iyi kayıtlı skor, Optuna ile ayarlanan LightGBM ile herkese açık sıralamada 0,5157 PR-AUC. Ekip lideriydim ve modelleme kodunun çoğunu yazdım. Yarışma verisi depoda yok.
