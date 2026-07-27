# 🚀 SpaceX Falcon 9 Landing Prediction

**Predicting first-stage booster landing outcomes with a calibrated ML pipeline — deployed as a live, interactive web app.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render)](https://spacex-falcon9-landing-prediction-ml.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Backend-black?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)
[![Scikit--Learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org/)

**🔗 Try it live:** [spacex-falcon9-landing-prediction-ml.onrender.com](https://spacex-falcon9-landing-prediction-ml.onrender.com/)
*(hosted on Render's free tier — first load may take ~30-50s to spin up)*

---

## The Problem

SpaceX advertises Falcon 9 launches at $62M, while competitors charge upward of $165M — the difference comes almost entirely from **reusing the first-stage booster**. Whether a booster lands successfully is not public knowledge in advance, but it's the single biggest driver of launch cost.

This project builds a machine learning system that predicts landing outcomes from historical launch data — the same kind of estimate a competing launch provider would build to bid intelligently against SpaceX.

---

## Dataset

The data covers **90 historical Falcon 9 launches**, collected via the SpaceX REST API and supplemented with Wikipedia web scraping, then cleaned and feature-engineered across the notebook's EDA stage.

| File | Rows × Cols | Contains |
|---|---|---|
| [`dataset_part_2.csv`](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv) | 90 × 1 target | `Class` — `1` = successful landing, `0` = failed landing |
| [`dataset_part_3.csv`](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_3.csv) | 90 × 83 features | Pre-engineered, one-hot encoded features — flight number, payload mass, and dummy columns for orbit type, launch site, booster version, and grid fins/legs/reuse status |

The feature set is deliberately small in row count (90 launches) but wide in encoded categories — this is why model selection leaned on 10-fold cross-validated accuracy rather than the 18-row held-out test split, which is too small to reliably separate close model performance on its own.

---

## What This Project Demonstrates

This isn't a notebook screenshot — it's a full pipeline taken from raw data to a **live, publicly deployed product**:

| Stage | What was done |
|---|---|
| **Data Collection** | SpaceX REST API + Wikipedia web scraping for historical launch records |
| **EDA** | Pandas, Matplotlib, Seaborn — identifying which features actually separate landings from failures |
| **Feature Engineering** | One-hot encoding of categorical launch data (orbit, launch site, booster version) |
| **Model Selection** | 4 candidate models tuned via `GridSearchCV` (cv=10): Logistic Regression, SVM, Decision Tree, KNN |
| **Model Choice** | Decision Tree — highest cross-validated accuracy (87.5%) across all candidates, not just best on the small 18-row test split |
| **Calibration** | Wrapped the tree in `CalibratedClassifierCV` so confidence scores reflect real probabilities, not just raw leaf purity |
| **Deployment** | Flask backend, dynamically generated form, trained once at startup, live on Render |

---

## Engineering Decisions Worth Noting

A few choices in this build go beyond "get the model working" and reflect production-thinking:

- **Calibrated probabilities, not raw tree output.** A shallow decision tree on ~72 training rows produces plenty of pure leaves — meaning naive `predict_proba()` often reports 100%/0% confidence even when that's not justified. `CalibratedClassifierCV` corrects this so the confidence score shown to a user is honest.
- **Dynamic form generation.** The web form isn't hardcoded — it's generated directly from the training data's columns. If the dataset changes, the form updates automatically and can't drift out of sync with what the model expects.
- **Smart, defensible demo defaults.** Instead of pre-filling the form with column-wise medians/modes (which can stitch together a feature combination that never occurred in a real launch), the app pre-fills it with an **actual historical launch** that the model confidently and correctly predicts — so the first thing a visitor sees is a real, honest example, not a synthetic best-case.
- **Reproducibility.** Random seeds are fixed throughout (`random_state=2`) so the same predictions and accuracy numbers reproduce on every deploy, not just once.

---

## Architecture

```
User
  │
  ▼
Flask Web Interface  →  Input Validation  →  Feature Vector Construction
  │
  ▼
StandardScaler  →  Calibrated Decision Tree  →  Prediction + Confidence Score
  │
  ▼
HTML Response
```

Model training happens **once at application startup**, not on every request — keeping prediction latency low while still training from source data every time the app boots.

---

## Tech Stack

- **Backend:** Python, Flask
- **ML:** scikit-learn (`DecisionTreeClassifier`, `CalibratedClassifierCV`, `StandardScaler`, `GridSearchCV`)
- **Data:** Pandas, NumPy
- **Deployment:** Render (Gunicorn-ready for production WSGI)

---

## Project Structure

```
project/
│
├── app.py                # Flask app: training pipeline + routes
├── SpaceX_Machine_Learning_Prediction.ipynb   # Full EDA + model comparison notebook
├── templates/
│   └── index.html
├── static/
├── requirements.txt
└── README.md
```

---

## Run It Locally

```bash
git clone https://github.com/AkashChauhanSoftEngi/SpaceX-Falcon9-Landing-Prediction-ML-Project.git
cd SpaceX-Falcon9-Landing-Prediction-ML-Project
pip install -r requirements.txt
python app.py
```

App runs at `http://localhost:5000`. For production:

```bash
gunicorn app:app
```

---

## Notebook vs. App

The notebook (`SpaceX_Machine_Learning_Prediction.ipynb`) contains the full exploratory workflow — EDA, all 4 models compared side by side with confusion matrices, and the GridSearchCV tuning that led to the final model choice. `app.py` productionizes exactly that winning pipeline into a live service, rather than re-deriving it separately — so the deployed model's behavior is traceable back to a documented, reasoned experiment.

---

## Author

**Akash Chauhan**
[GitHub](https://github.com/AkashChauhanSoftEngi) · Assistant Professor, CSE Department

---

*Dataset originally provided as part of the IBM Data Science Professional Certificate capstone; the modeling comparison, calibration, and full web deployment in this repository are original work built on top of that dataset.*
