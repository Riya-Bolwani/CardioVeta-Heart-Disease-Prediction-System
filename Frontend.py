import tkinter as tk
from tkinter import messagebox
from Backend import predict, save_to_db

# ✅ define this OUTSIDE submit()
def result_text(pred):
    return "Heart Disease" if pred == 1 else "No Heart Disease"


def submit():
    try:
        features = {
            'age': int(e[0].get()),
            'sex': int(e[1].get()),
            'cp': int(e[2].get()),
            'trestbps': int(e[3].get()),
            'chol': int(e[4].get()),
            'fbs': int(e[5].get()),
            'restecg': int(e[6].get()),
            'thalach': int(e[7].get()),
            'exang': int(e[8].get()),
            'oldpeak': float(e[9].get()),
            'slope': int(e[10].get()),
            'ca': int(e[11].get()),
            'thal': int(e[12].get())
        }

        result = predict(features)

        lr_pred, lr_prob = result["lr"]
        rf_pred, rf_prob = result["rf"]

        # Save results
        save_to_db(features, "Logistic Regression", lr_pred, lr_prob)
        save_to_db(features, "Random Forest", rf_pred, rf_prob)

        # ✅ Correct output display
        output.config(text=
            f"Logistic Regression: {result_text(lr_pred)} ({lr_prob:.2f})\n"
            f"Random Forest: {result_text(rf_pred)} ({rf_prob:.2f})"
        )

    except Exception as err:
        messagebox.showerror("Error", str(err))


# ---------------- UI ----------------
root = tk.Tk()
root.title("CardioVeta - Heart Disease Prediction")
root.geometry("500x650")

labels = [
    "Age",
    "Sex (1=Male,0=Female)",
    "Chest Pain (0-3)",
    "Blood Pressure(90-200)",
    "Cholesterol(150-400)",
    "Fasting Blood Sugar (1/0)",
    "Rest ECG (0-2)",
    "Max Heart Rate(70-210)",
    "Exercise Angina (1/0)",
    "Oldpeak(0-6)",
    "Slope (0-2)",
    "Vessels (0-4)",
    "Thalassemia (0-3)"
]

e = []

for i, text in enumerate(labels):
    tk.Label(root, text=text).grid(row=i, column=0, padx=10, pady=5)
    entry = tk.Entry(root)
    entry.grid(row=i, column=1, padx=10, pady=5)
    e.append(entry)

tk.Button(root, text="Predict", command=submit, bg="blue", fg="white").grid(row=14, columnspan=2, pady=15)

output = tk.Label(root, text="", font=("Arial", 12, "bold"))
output.grid(row=15, columnspan=2)

root.mainloop()