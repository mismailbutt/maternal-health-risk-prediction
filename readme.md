# Maternal Health Risk Checker

Predicts low, mid or high pregnancy risk from six health readings.

## Run
```
pip install -r requirements.txt
python train.py
python -m uvicorn app:app --reload
```
## Input Ranges
The app accepts only these values:

| Input | Accepted range |
|---|---|
| Age (years) | 10 to 70 |
| Upper BP, systolic (mmHg) | 70 to 200 |
| Lower BP, diastolic (mmHg) | 40 to 130 |
| Blood sugar (mg/dL) | 60 to 450 |
| Body temperature (°F) | 95 to 106 |
| Heart rate (bpm) | 40 to 140 |

These are input limits of the app, not normal medical ranges. Predictions for unusual values are less reliable.

## Model
Random Forest in a scikit-learn Pipeline, tuned with 5-fold GridSearchCV.
Accuracy 70%, high-risk recall 70%, mid-risk recall 19%.

Blood sugar: 60 to 450 mg/dL.

**Screening aid only, not a diagnosis.**

Data: Ahmed, M. (2020), UCI Maternal Health Risk, CC BY 4.0.
https://doi.org/10.24432/C5DP5D
## Contributors
- **Muhammad Ismail Butt** (2025-AI-416)
- Muhammad Usharib (2025-AI-394)
- Karam Elahi (2025-AI-413)
