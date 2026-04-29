import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import joblib

# ---------------- LOAD DATA ----------------
data = pd.read_csv("heart.csv")

# ---------------- DEBUG: SEE COLUMN NAMES ----------------
print("Columns in dataset:\n", data.columns)

# ---------------- HANDLE MISSING VALUES ----------------
data = data.fillna(data.median(numeric_only=True))

# ---------------- CONVERT CATEGORICAL ----------------
data = pd.get_dummies(data, drop_first=True)

# ---------------- SELECT FEATURES ----------------
# Automatically select all except target column
if "target" in data.columns:
    X = data.drop("target", axis=1)
    y = data["target"]
elif "HeartDisease" in data.columns:
    X = data.drop("HeartDisease", axis=1)
    y = data["HeartDisease"]
else:
    raise Exception("❌ Target column not found!")

# ---------------- SPLIT DATA ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

# ---------------- TRAIN MODELS ----------------
lr = LogisticRegression(max_iter=2000)
rf = RandomForestClassifier(n_estimators=100)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# ---------------- EVALUATION ----------------
def evaluate(y_test, y_pred, name):
    print(f"\n📊 {name} Performance:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("Precision:", round(precision_score(y_test, y_pred), 3))
    print("Recall:", round(recall_score(y_test, y_pred), 3))
    print("F1 Score:", round(f1_score(y_test, y_pred), 3))
    print("AUC Score:", round(roc_auc_score(y_test, y_pred), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------- SHOW METRICS ----------------
evaluate(y_test, lr_pred, "Logistic Regression")
evaluate(y_test, rf_pred, "Random Forest")

# ---------------- SAVE MODELS ----------------
joblib.dump(lr, "lr_model.pkl")
joblib.dump(rf, "rf_model.pkl")

print("\n✅ Models trained and saved successfully!")