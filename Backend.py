import joblib
import sqlite3
import os

# LOAD MODELS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
lr = joblib.load(os.path.join(BASE_DIR, "lr_model.pkl"))
rf = joblib.load(os.path.join(BASE_DIR, "rf_model.pkl"))


# 🔹 PREDICT FUNCTION (your existing one)
def predict(features):
    data = [[
        features['age'], features['sex'], features['cp'],
        features['trestbps'], features['chol'], features['fbs'],
        features['restecg'], features['thalach'],
        features['exang'], features['oldpeak'],
        features['slope'], features['ca'], features['thal']
    ]]

    lr_pred = lr.predict(data)[0]
    lr_prob = lr.predict_proba(data)[0][1]

    rf_pred = rf.predict(data)[0]
    rf_prob = rf.predict_proba(data)[0][1]

    return {
        "lr": (lr_pred, lr_prob),
        "rf": (rf_pred, rf_prob)
    }


# 🔥 ADD THIS FUNCTION (MISSING PART)
def save_to_db(features, model, prediction, probability):
    conn = sqlite3.connect("cardioveta.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO Patients (
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        features['age'], features['sex'], features['cp'],
        features['trestbps'], features['chol'], features['fbs'],
        features['restecg'], features['thalach'],
        features['exang'], features['oldpeak'],
        features['slope'], features['ca'], features['thal']
    ))

    pid = cursor.lastrowid

    cursor.execute("""
    INSERT INTO Predictions (patient_id, model, prediction, probability)
    VALUES (?, ?, ?, ?)
    """, (pid, model, prediction, probability))

    conn.commit()
    conn.close()