# 🛒 E-Commerce Fraud Detection System (ANN)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://e-commerce-fraud-detection-ann.streamlit.app/)

An end-to-end **Deep Learning** web application that predicts potentially fraudulent e-commerce transactions in real time using an **Artificial Neural Network (ANN)** built with TensorFlow/Keras and deployed on Streamlit Cloud.

🔗 **Live Demo:** [e-commerce-fraud-detection-ann.streamlit.app](https://e-commerce-fraud-detection-ann.streamlit.app/)

---

## 📌 Problem & Solution

E-commerce fraud datasets are heavily imbalanced, and raw identifiers like `device_id` and `ip_address` cannot be fed directly into a neural network or typed manually by users in a live demo.

This project solves both challenges:
- **Modeling:** Combines behavioral & temporal feature engineering, frequency encoding, **SMOTE** oversampling, and **Optuna** hyperparameter tuning to boost fraud recall without sacrificing overall stability.
- **Deployment UX:** Provides one-click **Legitimate**, **Fraudulent**, and **New / Unseen Customer** presets, optional Device ID input, and automatic parsing for both standard IPv4 addresses (`192.168.1.1`) and numeric dataset IPs.

---

## ✨ Key Features

- **Real-Time Fraud Scoring:** Outputs Fraud vs. Legitimate probabilities and classification using a trained Keras ANN (`artifacts/model.keras`).
- **One-Click Demo Presets:** Instantly test verified legitimate, fraudulent, or unseen-customer transactions without needing dataset IDs.
- **Flexible Input Handling:** Supports optional `device_id`, standard IPv4 or numeric `ip_address`, and inspects engineered features directly in the UI.
- **Reproducible Pipeline:** Saves the exact `MinMaxScaler` / `OneHotEncoder` (`preprocessor.pkl`), frequency maps (`frequency_maps.pkl`), and feature schema (`feature_columns.pkl`) for inference consistency.

---

## ⚙️ Feature Engineering & Preprocessing

From raw transaction fields (`Fraud_Data.csv`), the pipeline engineers:
- **Temporal features:** `purchase_hour`, `purchase_dayofweek`, `purchase_month`
- **Behavioral signal:** `account_age_hours` (time elapsed between account signup and purchase)
- **Entity frequency encoding:** `device_id_frequency` and `ip_address_frequency` (learned from training data; unseen/blank values default to `0`)
- **Scaling & Encoding:** `MinMaxScaler` on numerical features and `OneHotEncoder(drop="first", handle_unknown="ignore")` on categorical features (`source`, `browser`, `sex`)

---

## 📊 Model Performance (Test Set: 30,223 Transactions)

| Metric | Baseline ANN | Tuned ANN (Optuna + SMOTE) |
| :--- | :---: | :---: |
| **Accuracy** | 94.93% | 92.51% |
| **Balanced Accuracy** | — | 79.77% |
| **Fraud Recall** | 49.89% | **64.10%** |
| **Fraud Precision** | 93.00% | 59.26% |
| **F1-Score (Fraud)** | 65.00% | 61.59% |
| **PR-AUC (Avg. Precision)** | 0.6138 | **0.6678** |
| **ROC-AUC** | — | **0.8155** |

> Tuning with **Optuna** (layers, units, dropout, L1/L2 regularization, optimizer, learning rate, batch size) and **SMOTE** increased fraud detection **Recall from 49.89% to 64.10%** and **PR-AUC from 0.6138 to 0.6678**.

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow / Keras (`2.22.0`)
- **Hyperparameter Tuning:** Optuna
- **Data & Preprocessing:** Pandas, NumPy, Scikit-learn (`ColumnTransformer`, `MinMaxScaler`, `OneHotEncoder`)
- **Web App & Deployment:** Streamlit (`1.68.0`), Streamlit Cloud

---

## 📁 Project Structure

```text
├── app.py                        # Streamlit web application
├── main.ipynb                    # EDA, feature engineering, Optuna tuning & ANN training
├── requirements.txt              # Pinned dependencies for Streamlit Cloud
├── Fraud_Data.csv                # E-commerce transaction dataset
└── artifacts/
    ├── model.keras               # Trained ANN model
    ├── preprocessor.pkl          # Fitted ColumnTransformer (scaler + encoder)
    ├── frequency_maps.pkl        # Training frequency maps for device_id & ip_address
    └── feature_columns.pkl       # Expected numerical and categorical column order
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/Rakshitha152003/E-Commerce-Fraud-Detection-ANN.git
cd E-Commerce-Fraud-Detection-ANN
pip install -r requirements.txt
streamlit run app.py
```

---

## 👩‍💻 Author

**Madishetti Rakshitha**

- **GitHub:** [github.com/Rakshitha152003](https://github.com/Rakshitha152003)
- **LinkedIn:** [linkedin.com/in/madishetti-rakshitha](https://www.linkedin.com/in/madishetti-rakshitha/)
