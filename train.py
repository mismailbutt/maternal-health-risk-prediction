import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------- Load and clean ----------
df = pd.read_csv("data.csv")
print("Rows before cleaning:", len(df))
df = df.drop_duplicates()
df = df[df["HeartRate"] >= 30]  # a heart rate like 7 is a typing mistake
print("Rows after cleaning:", len(df))

X = df.drop(columns="RiskLevel")  # the 6 inputs
y = df["RiskLevel"]               # the answer

# ---------- Keep a test set aside ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------- One Pipeline: preprocessing + model ----------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])

# ---------- Cross-validated hyperparameter search ----------
param_grid = [
    {"model": [LogisticRegression(max_iter=1000)], "model__C": [0.1, 1, 10],
     "model__class_weight": [None, "balanced"]},
    {"model": [RandomForestClassifier(random_state=42)],
     "model__n_estimators": [100, 200],
     "model__max_depth": [3, 5, None],
     "model__class_weight": [None, "balanced"]},
]
search = GridSearchCV(pipe, param_grid, cv=5, scoring="f1_macro")
search.fit(X_train, y_train)
print("Best settings:", search.best_params_)
print("Cross-validation F1:", round(search.best_score_, 3))

# ---------- Score on the held-out test set ----------
pred = search.predict(X_test)
labels = ["low risk", "mid risk", "high risk"]
accuracy = accuracy_score(y_test, pred)
high_recall = float(recall_score(y_test, pred, labels=["high risk"], average="macro"))
matrix = confusion_matrix(y_test, pred, labels=labels)

print("Test accuracy:", round(accuracy, 3))
print("High-risk recall:", round(high_recall, 3))
print(classification_report(y_test, pred))
print(matrix)

# ---------- Save the model, then reload it ----------
joblib.dump(search.best_estimator_, "model.joblib")
loaded = joblib.load("model.joblib")
assert (loaded.predict(X_test) == pred).all()
print("Saved model reloads correctly")

# ---------- Save scores for the web app ----------
with open("results.json", "w") as f:
    json.dump({
        "accuracy": round(float(accuracy), 3),
        "high_risk_recall": round(float(high_recall), 3),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
    }, f, indent=2)