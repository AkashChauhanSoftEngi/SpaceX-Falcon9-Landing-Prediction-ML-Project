# SpaceX Falcon 9 Landing Prediction Web Application

## Demo
You can view the live deployment here: https://spacex-falcon9-landing-prediction-ml.onrender.com/

## Overview

This application predicts whether a SpaceX Falcon 9 first-stage booster will successfully land based on historical launch data.

The system combines:

- Flask Web Framework
- Scikit-Learn Machine Learning Pipeline
- Decision Tree Classifier
- Probability Calibration
- Dynamic HTML Form Generation

The model is trained automatically when the application starts and serves predictions through a web interface.

---

# System Architecture

```text
User
  │
  ▼
Flask Web Interface
  │
  ▼
Input Validation
  │
  ▼
Feature Vector Construction
  │
  ▼
StandardScaler
  │
  ▼
Decision Tree Model
  │
  ▼
Prediction + Confidence Score
  │
  ▼
HTML Response
```

---

# Dataset

The application uses two datasets provided by IBM Data Science Capstone.

## Target Dataset

```text
dataset_part_2.csv
```

Contains:

```text
Class
```

Where:

```text
1 = Successful Landing
0 = Failed Landing
```

---

## Feature Dataset

```text
dataset_part_3.csv
```

Contains:

```text
FlightNumber
PayloadMass
Orbit_GTO
Orbit_LEO
LaunchSite_CCAFS
...
```

The dataset is already preprocessed and one-hot encoded.

---

# Machine Learning Pipeline

The application follows the same workflow used in the original notebook.

## Step 1 — Load Dataset

```python
data = pd.read_csv(DATA_URL_Y)
X = pd.read_csv(DATA_URL_X)
```

Loads:

```text
Features (X)
Labels (Y)
```

---

## Step 2 — Standardization

```python
SCALER = StandardScaler()
X_scaled = SCALER.fit_transform(X)
```

Purpose:

- Normalize feature values
- Improve model stability
- Match notebook workflow

---

## Step 3 — Train/Test Split

```python
train_test_split(
    X_scaled,
    Y,
    test_size=0.2,
    random_state=2
)
```

Split:

```text
80% Training
20% Testing
```

---

## Step 4 — Model Training

### Selected Model

```text
Decision Tree Classifier
```

Reason:

The original notebook reported the highest cross-validation accuracy among all evaluated models.

### Hyperparameters

```python
{
    "criterion": "entropy",
    "max_depth": 4,
    "max_features": "sqrt",
    "min_samples_leaf": 4,
    "min_samples_split": 5,
    "splitter": "random",
    "random_state": 2
}
```

---

## Step 5 — Probability Calibration

The Decision Tree is wrapped using:

```python
CalibratedClassifierCV
```

Purpose:

```text
Convert raw tree probabilities
into smoother and more reliable confidence scores.
```

Without calibration:

```text
Prediction = 100%
```

may simply mean:

```text
All training samples in a leaf belonged to one class.
```

Calibration provides more realistic probabilities.

---

# Application Startup

The application trains the model once during startup.

```python
train_model()
```

Outputs:

```text
Trained Model
Scaler
Feature Metadata
Default Form Values
Performance Statistics
```

Stored globally for future requests.

---

# Dynamic Form Generation

The form is automatically generated from the dataset columns.

Example:

```text
Orbit
Launch Site
Booster Version
```

Advantages:

- No hardcoded dropdown values
- Automatically adapts to dataset changes
- Prevents feature mismatch

---

# Smart Default Values

Instead of using arbitrary values, the application:

1. Evaluates all historical launches
2. Finds a successful launch
3. Selects the one with the highest predicted confidence

This launch is used to prepopulate the form.

Benefits:

```text
Realistic Example
Valid Feature Combination
Strong Demonstration Scenario
```

---

# Flask Routes

## Home Route

```python
GET /
```

Function:

```python
index()
```

Responsibilities:

- Render input form
- Display model information
- Populate default values

---

## Prediction Route

```python
POST /predict
```

Function:

```python
predict()
```

Responsibilities:

1. Receive form data
2. Build feature vector
3. Scale input
4. Generate prediction
5. Calculate confidence score
6. Render result page

---

# Feature Vector Construction

Function:

```python
build_feature_vector()
```

Purpose:

Convert user input into the exact feature format expected by the model.

Example:

Input:

```text
Orbit = LEO
LaunchSite = CCAFS
PayloadMass = 5000
```

Generated Vector:

```text
[120,5000,1,0,0,1,0,0,...]
```

Column ordering exactly matches training data.

---

# Prediction Workflow

```text
User Input
      │
      ▼
build_feature_vector()
      │
      ▼
SCALER.transform()
      │
      ▼
MODEL.predict()
      │
      ▼
MODEL.predict_proba()
      │
      ▼
Prediction Result
```

---

# Response Structure

Example:

```python
{
    "label": "Landing predicted",
    "success": True,
    "confidence": 94.2
}
```

---

# Performance Information

The application stores:

```python
TRAIN_INFO
```

Including:

```text
Number of Samples
Number of Features
Model Type
Test Accuracy
Demo Confidence
```

Displayed on the user interface.

---

# Project Structure

```text
project/
│
├── app.py
│
├── templates/
│   └── index.html
│
├── static/
│
├── requirements.txt
│
└── README.md
```

---

# Deployment Notes

The application supports:

```text
Local Execution
Gunicorn
Cloud Platforms
Containerized Deployment
```

Startup Command:

```bash
python app.py
```

Production Example:

```bash
gunicorn app:app
```

---

# End-to-End Flow

```text
Application Starts
        │
        ▼
Load Datasets
        │
        ▼
Train Model
        │
        ▼
User Opens Website
        │
        ▼
GET /
        │
        ▼
Display Form
        │
        ▼
User Enters Features
        │
        ▼
POST /predict
        │
        ▼
Create Feature Vector
        │
        ▼
Scale Features
        │
        ▼
Predict Landing
        │
        ▼
Generate Confidence Score
        │
        ▼
Render Result
```

---

# Key Design Decisions

- Uses the best-performing Decision Tree model from notebook experiments.
- Uses calibrated probabilities for improved confidence estimates.
- Generates forms dynamically from training columns.
- Uses reproducible random seeds.
- Trains once at startup for fast prediction latency.
- Preserves feature ordering between training and inference.
