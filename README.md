# NASA Kepler Exoplanet Detection Using Machine Learning

An end-to-end Machine Learning classification pipeline and Flask web application that distinguishes **Confirmed Exoplanets** from **False Positives** using raw astrophysical transit measurements from the NASA Kepler Space Telescope dataset.

---

## Project Highlights
* **Leakage-Free Preprocessing:** Removed identifier columns and NASA disposition/vetting flags (`koi_score`, `koi_fpflag_*`) so models learn purely from physical transit and stellar characteristics across **7,316** labeled observations (`5,023` False Positives, `2,293` Confirmed Exoplanets) and **36** numerical features.
* **Model Benchmarking & Evaluation:** Evaluated Logistic Regression against a Random Forest Classifier using an 80/20 stratified split, 5-fold cross-validation, ROC-AUC, and confusion matrix diagnostics.
* **Interactive Flask Web App:** Deployed a streamlined 6-feature Random Forest model (`web_exoplanet_model.joblib`) behind a Flask backend (`app.py`) with 1-click NASA Kepler presets for real-time inference.

---

## Model Performance (36 Astrophysical Features)

| Model | Test Accuracy | Confirmed Precision | Confirmed Recall | Confirmed F1-Score | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 91.0% | 0.86 | 0.83 | 0.85 | — |
| **Random Forest Classifier** | **94.0%** | **0.93** | **0.87** | **0.90** | **0.909 (±0.008)** |

---

## Project Structure

```text
Exoplanet-Detection-Using-ML/
├── kepler_exoplanet_pipeline.ipynb  # EDA, preprocessing, model comparison, evaluation & export
├── app.py                           # Flask web server for real-time exoplanet inference
├── templates/
│   └── index.html                   # Web interface with NASA Kepler signal presets
├── exoplanet_rf_model.joblib        # Full 36-feature Random Forest model
├── web_exoplanet_model.joblib       # Streamlined 6-feature model used by the Flask app
├── pyproject.toml                   # Project metadata & dependencies (managed via uv)
└── uv.lock                          # Locked dependency versions