import ipaddress
import pickle
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="E-Commerce Fraud Detection",
    page_icon="🛒",
    layout="wide"
)

# --------------------------------------------------
# 2. PROJECT TITLE
# --------------------------------------------------

st.title("🛒 E-Commerce Fraud Detection System")
st.subheader("AI-Powered Fraud Prediction Using Artificial Neural Networks")

st.markdown("""
This application uses an Artificial Neural Network (ANN) to identify
potentially fraudulent e-commerce transactions.
Use a sample preset below or enter custom transaction details to get a prediction.
""")

st.divider()

# --------------------------------------------------
# 3. LOAD SAVED MODEL AND PICKLE FILES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"


@st.cache_resource
def load_artifacts():

    model = tf.keras.models.load_model(
        ARTIFACT_DIR / "model.keras"
    )

    with open(ARTIFACT_DIR / "preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)

    with open(ARTIFACT_DIR / "frequency_maps.pkl", "rb") as f:
        frequency_maps = pickle.load(f)

    with open(ARTIFACT_DIR / "feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)

    return model, preprocessor, frequency_maps, feature_columns


try:
    model, preprocessor, frequency_maps, feature_columns = load_artifacts()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info("Check that all four saved files are inside the artifacts folder.")
    st.stop()


# --------------------------------------------------
# 4. SAMPLE PRESETS & HELPERS
# --------------------------------------------------

SAMPLE_PRESETS = {
    "legit": {
        "purchase_value": 34.0,
        "age": 39,
        "sex": "M",
        "source": "SEO",
        "browser": "Chrome",
        "device_id": "QVPSPJUOCKZAR",
        "ip_address": "732758368.79972",
        "signup_date": date(2015, 2, 24),
        "signup_time": time(22, 55, 49),
        "purchase_date": date(2015, 4, 18),
        "purchase_time": time(2, 47, 11),
    },
    "fraud": {
        "purchase_value": 38.0,
        "age": 43,
        "sex": "M",
        "source": "Ads",
        "browser": "Safari",
        "device_id": "ITUMJCKWEYNDD",
        "ip_address": "3874757617.26129",
        "signup_date": date(2015, 1, 10),
        "signup_time": time(23, 23, 25),
        "purchase_date": date(2015, 1, 10),
        "purchase_time": time(23, 23, 26),
    },
    "new_user": {
        "purchase_value": 100.0,
        "age": 25,
        "sex": "M",
        "source": "Direct",
        "browser": "Chrome",
        "device_id": "",
        "ip_address": "",
        "signup_date": date.today(),
        "signup_time": time(9, 0),
        "purchase_date": date.today(),
        "purchase_time": time(10, 0),
    },
}


PRESET_LABELS = {
    "legit": "✅ Legitimate Sample",
    "fraud": "⚠️ Fraudulent Sample",
    "new_user": "🆕 New / Unseen Customer",
}


def apply_preset(preset_key: str):
    for field, val in SAMPLE_PRESETS[preset_key].items():
        st.session_state[field] = val
    st.session_state["active_preset"] = preset_key
    st.session_state["run_prediction"] = True


def parse_ip_to_numeric(raw_ip: str):
    """Accept either numeric dataset IPs or standard IPv4 strings (e.g. 192.168.1.1)."""
    cleaned = raw_ip.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        try:
            return float(int(ipaddress.IPv4Address(cleaned)))
        except ipaddress.AddressValueError as exc:
            raise ValueError(
                "Enter a valid IPv4 address (e.g., 192.168.1.1), a numeric IP, or leave blank."
            ) from exc


# Initialize form defaults once
for k, v in SAMPLE_PRESETS["legit"].items():
    if k not in st.session_state:
        st.session_state[k] = v
if "active_preset" not in st.session_state:
    st.session_state["active_preset"] = "legit"
if "run_prediction" not in st.session_state:
    st.session_state["run_prediction"] = False


# --------------------------------------------------
# 5. TRANSACTION DETAILS INPUT
# --------------------------------------------------

st.header("📋 Enter Transaction Details")
st.caption("Don't have a dataset Device ID or IP? Load a sample preset or leave them blank to simulate a new/unseen customer.")

preset_col1, preset_col2, preset_col3 = st.columns(3)
with preset_col1:
    st.button(
        "✅ Load Legitimate Sample",
        use_container_width=True,
        on_click=apply_preset,
        args=("legit",),
    )
with preset_col2:
    st.button(
        "⚠️ Load Fraudulent Sample",
        use_container_width=True,
        on_click=apply_preset,
        args=("fraud",),
    )
with preset_col3:
    st.button(
        "🆕 New / Unseen Customer",
        use_container_width=True,
        on_click=apply_preset,
        args=("new_user",),
    )

if st.session_state.get("active_preset") in PRESET_LABELS:
    st.info(f"Active preset: **{PRESET_LABELS[st.session_state['active_preset']]}** (you can edit any field below and click Predict)")

col1, col2 = st.columns(2)

with col1:

    purchase_value = st.number_input(
        "Purchase Value ($)",
        min_value=0.0,
        step=10.0,
        key="purchase_value",
    )

    age = st.number_input(
        "Customer Age",
        min_value=1,
        max_value=120,
        key="age",
    )

    sex = st.selectbox(
        "Gender",
        ["M", "F"],
        key="sex",
    )

    source = st.selectbox(
        "Traffic Source",
        ["SEO", "Ads", "Direct"],
        key="source",
    )

    browser = st.selectbox(
        "Browser",
        ["Chrome", "Safari", "IE", "FireFox", "Opera"],
        key="browser",
    )

with col2:

    device_id = st.text_input(
        "Device ID (optional)",
        placeholder="Leave blank for new device, or e.g. QVPSPJUOCKZAR",
        help="Used to look up how often this device appeared in historical transactions. Leave blank to treat as a new/unseen device (frequency = 0).",
        key="device_id",
    )

    ip_address = st.text_input(
        "IP Address (optional)",
        placeholder="Leave blank, enter IPv4 (192.168.1.1), or numeric IP",
        help="Supports standard IPv4 addresses, numeric dataset IPs, or blank for an unseen IP (frequency = 0).",
        key="ip_address",
    )

    signup_date = st.date_input(
        "Account Signup Date",
        key="signup_date",
    )

    signup_time = st.time_input(
        "Account Signup Time",
        key="signup_time",
    )

    purchase_date = st.date_input(
        "Purchase Date",
        key="purchase_date",
    )

    purchase_time = st.time_input(
        "Purchase Time",
        key="purchase_time",
    )

predict_clicked = st.button(
    "🔍 Predict Transaction",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 6. FEATURE ENGINEERING AND PREDICTION
# --------------------------------------------------

if predict_clicked or st.session_state.get("run_prediction", False):
    st.session_state["run_prediction"] = False

    try:

        signup_datetime = datetime.combine(
            signup_date, signup_time
        )

        purchase_datetime = datetime.combine(
            purchase_date, purchase_time
        )

        if purchase_datetime < signup_datetime:
            st.warning("Purchase time cannot be earlier than signup time.")
            st.stop()

        ip_value = parse_ip_to_numeric(ip_address)

        # Feature engineering
        account_age_hours = (
            purchase_datetime - signup_datetime
        ).total_seconds() / 3600

        # Frequency encoding (unseen/blank defaults to 0)
        clean_device_id = device_id.strip()
        device_frequency = (
            frequency_maps["device_id"].get(clean_device_id, 0)
            if clean_device_id
            else 0
        )

        ip_frequency = (
            frequency_maps["ip_address"].get(
                ip_value,
                frequency_maps["ip_address"].get(ip_address.strip(), 0),
            )
            if ip_value is not None
            else 0
        )

        # Prepare input data matching training feature names
        input_data = pd.DataFrame([{
            "purchase_value": purchase_value,
            "age": age,
            "purchase_hour": purchase_datetime.hour,
            "purchase_dayofweek": purchase_datetime.weekday(),
            "purchase_month": purchase_datetime.month,
            "account_age_hours": account_age_hours,
            "device_id_frequency": device_frequency,
            "ip_address_frequency": ip_frequency,
            "source": source,
            "browser": browser,
            "sex": sex,
        }])

        # Match the notebook's training feature order
        ordered_columns = (
            feature_columns["num_cols"] + feature_columns["cat_cols"]
            if isinstance(feature_columns, dict)
            else feature_columns
        )
        input_data = input_data.reindex(
            columns=ordered_columns,
            fill_value=0
        )

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_data)

        # ANN prediction
        prediction_probability = float(
            model.predict(processed_data, verbose=0)[0][0]
        )

        threshold = 0.5

        st.divider()
        st.header("📊 Fraud Detection Result")

        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric(
                "Fraud Probability",
                f"{prediction_probability * 100:.2f}%"
            )

        with res_col2:
            st.metric(
                "Legitimate Probability",
                f"{(1 - prediction_probability) * 100:.2f}%"
            )

        if prediction_probability >= threshold:

            st.error("⚠️ Potentially Fraudulent Transaction")

            st.write(
                "The ANN model has classified this transaction "
                "as potentially fraudulent."
            )

        else:

            st.success("✅ Legitimate Transaction")

            st.write(
                "The ANN model has classified this transaction "
                "as legitimate."
            )

        with st.expander("View Engineered Features"):
            st.dataframe(input_data, use_container_width=True, hide_index=True)

        st.caption(
            "This is a machine-learning prediction, not a guarantee "
            "that a transaction is safe or fraudulent."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
        st.info(
            "Check that the input features, frequency maps, "
            "and preprocessing steps match your training notebook."
        )


# --------------------------------------------------
# 7. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Developed by <b>Madishetti Rakshitha</b> using Python, TensorFlow, "
    "Artificial Neural Networks and Streamlit · "
    "<a href='https://github.com/Rakshitha152003' target='_blank'>GitHub</a> · "
    "<a href='https://www.linkedin.com/in/madishetti-rakshitha/' target='_blank'>LinkedIn</a></center>",
    unsafe_allow_html=True
)
