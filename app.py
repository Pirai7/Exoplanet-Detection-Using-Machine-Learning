import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved 6-feature Random Forest model once at startup

model = joblib.load("web_exoplanet_model.joblib")
FEATURES = ['koi_period', 'koi_prad', 'koi_depth', 'koi_teq', 'koi_insol', 'koi_steff']

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])

def predict():
    # Read the 6 numbers from the HTML form in exact feature order

    values = [float(request.form[col]) for col in FEATURES]
    input_df = pd.DataFrame([values], columns=FEATURES)

    #  Generate class prediction and confidence probability
    
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    label = "CONFIRMED EXOPLANET" if pred == 1 else "FALSE POSITIVE"
    return render_template("index.html", prediction=label, confidence=f"{prob:.2%}")

if __name__ == "__main__":
    app.run(debug=True)

