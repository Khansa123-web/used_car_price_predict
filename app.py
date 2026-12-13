import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoPrice | Car Valuation",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# 2. LOGGING
# --------------------------------------------------

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)

logger = logging.getLogger("autoprice")
logger.info("AutoPrice application started")


# --------------------------------------------------
# 3. FILE PATHS AND CURRENCY RATE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_model.pkl"
DATA_PATH = BASE_DIR / "data" / "car_data.csv"

# Approximate INR to PKR conversion rate.
# Update this rate when the exchange rate changes.
INR_TO_PKR_RATE = 2.9868


# --------------------------------------------------
# 4. CHECK REQUIRED FILES
# --------------------------------------------------

if not MODEL_PATH.is_file():
    logger.error("Model file is missing")

    st.error("The trained model file (best_model.pkl) was not found.")
    st.info("Keep best_model.pkl in the same folder as app.py.")

    st.stop()


if not DATA_PATH.is_file():
    logger.error("Dataset file is missing")

    st.error("The dataset file (car_data.csv) was not found.")
    st.info("Keep car_data.csv inside the data folder.")

    st.stop()


# --------------------------------------------------
# 5. LOAD MODEL AND DATASET
# --------------------------------------------------

@st.cache_resource
def load_model(model_path, modified_time):
    logger.info("Loading trained model")
    return joblib.load(model_path)


@st.cache_data
def load_data(data_path, modified_time):
    logger.info("Loading car dataset")
    return pd.read_csv(data_path)


try:

    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime
    )

    df = load_data(
        str(DATA_PATH),
        DATA_PATH.stat().st_mtime
    )

    required_columns = [
        "Brand",
        "Model",
        "Selling_Price",
        "Year",
        "KM_Driven",
        "Fuel",
        "Seller_Type",
        "Transmission",
        "Owner"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dataset is missing columns: "
            + ", ".join(missing_columns)
        )

    if df.empty:
        raise ValueError("The dataset is empty.")

except Exception:

    logger.exception("Model or dataset loading failed")

    st.error(
        "AutoPrice could not load its model or dataset. "
        "Please check the project files."
    )

    st.stop()


# --------------------------------------------------
# 6. CUSTOM UI DESIGN
# --------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background: #F3F6FA;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    .hero {
        background: linear-gradient(120deg, #101D35, #087F8C);
        padding: 38px;
        border-radius: 20px;
        margin-bottom: 25px;
        box-shadow: 0 6px 20px rgba(16, 29, 53, 0.12);
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 42px !important;
        font-weight: 800 !important;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: #E1F4F4 !important;
        font-size: 16px;
        margin-bottom: 5px;
    }

    .feature-card {
        background: #FFFFFF;
        padding: 18px 12px;
        border-radius: 14px;
        border: 1px solid #E1E8F0;
        text-align: center;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.04);
    }

    .feature-card h3 {
        color: #087F8C;
        font-size: 18px;
        margin: 0 0 7px 0;
    }

    .feature-card p {
        color: #64748B;
        font-size: 13px;
        margin: 0;
    }

    .section-heading {
        color: #172B45;
        font-size: 25px;
        font-weight: 800;
        margin-top: 22px;
        margin-bottom: 5px;
    }

    .section-description {
        color: #718096;
        font-size: 14px;
        margin-bottom: 18px;
    }

    .field-label {
        display: inline-block;
        color: #087F8C;
        background: #DDF3EF;
        border-left: 5px solid #087F8C;
        border-radius: 8px;
        padding: 8px 13px;
        margin: 7px 0;
        font-size: 15px;
        font-weight: 800;
        letter-spacing: 0.2px;
    }

    div[data-baseweb="input"] input,
    div[data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: #D5DFEA;
        background-color: #FFFFFF;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #087F8C, #10A6A0);
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        min-height: 54px;
        font-size: 17px;
        font-weight: 750;
        width: 100%;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        background: #06636D;
        color: #FFFFFF;
        border: none;
    }

    .result-card {
        background: linear-gradient(120deg, #E1F7F1, #FFFFFF);
        padding: 28px;
        border-radius: 18px;
        border: 1px solid #B6E6DA;
        border-left: 7px solid #087F8C;
        margin-top: 20px;
        box-shadow: 0 5px 18px rgba(8, 127, 140, 0.08);
    }

    .result-label {
        color: #087F8C;
        font-size: 17px;
        font-weight: 800;
    }

    .result-price {
        color: #123047;
        font-size: 38px;
        font-weight: 850;
        margin-top: 8px;
    }

    .summary-heading {
        color: #172B45;
        font-size: 20px;
        font-weight: 800;
        margin-top: 24px;
        margin-bottom: 10px;
    }

    .footer {
        text-align: center;
        color: #718096;
        padding: 28px;
        font-size: 13px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>AutoPrice</h1>
        <p><b>SMART USED CAR PRICE PREDICTION</b></p>
        <p>
            Discover the estimated value of your car
            with the power of Machine Learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 8. FEATURE CARDS
# --------------------------------------------------

card1, card2, card3 = st.columns(3)

with card1:
    st.markdown(
        """
        <div class="feature-card">
            <h3>Instant Results</h3>
            <p>Get an estimated car price in seconds.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with card2:
    st.markdown(
        """
        <div class="feature-card">
            <h3>ML Powered</h3>
            <p>Predictions from a trained ML pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with card3:
    st.markdown(
        """
        <div class="feature-card">
            <h3>Smart Valuation</h3>
            <p>Estimate value using your car details.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 9. INPUT SECTION
# --------------------------------------------------

st.markdown(
    """
    <div class="section-heading">
        Enter Your Car Details
    </div>

    <div class="section-description">
        Select the information below to estimate
        your car's selling price.
    </div>
    """,
    unsafe_allow_html=True
)


col1, col2 = st.columns(2, gap="large")


with col1:

    st.markdown("##### Manufacturing Details")

    st.markdown(
        '<div class="field-label">Manufacturing Year</div>',
        unsafe_allow_html=True
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2018,
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="field-label">Kilometers Driven</div>',
        unsafe_allow_html=True
    )

    km_input = st.text_input(
        "Kilometers Driven",
        value="30000",
        placeholder="Enter kilometers manually, e.g. 50000",
        label_visibility="collapsed",
        key="km_driven_input"
    )

    brands = sorted(
        df["Brand"].dropna().astype(str).unique().tolist()
    )

    if not brands:
        logger.error("No car brands found")
        st.error("No car brands are available in the dataset.")
        st.stop()

    st.markdown(
        '<div class="field-label">Car Brand</div>',
        unsafe_allow_html=True
    )

    brand = st.selectbox(
        "Car Brand",
        brands,
        label_visibility="collapsed"
    )

    models = sorted(
        df.loc[
            df["Brand"].astype(str) == brand,
            "Model"
        ].dropna().astype(str).unique().tolist()
    )

    if not models:
        logger.error("No car models found for selected brand")
        st.error("No models are available for this brand.")
        st.stop()

    st.markdown(
        '<div class="field-label">Car Model</div>',
        unsafe_allow_html=True
    )

    model_name = st.selectbox(
        "Car Model",
        models,
        label_visibility="collapsed"
    )


with col2:

    st.markdown("##### Vehicle Specifications")

    fuel_options = sorted(
        df["Fuel"].dropna().astype(str).unique().tolist()
    )

    seller_options = sorted(
        df["Seller_Type"].dropna().astype(str).unique().tolist()
    )

    transmission_options = sorted(
        df["Transmission"].dropna().astype(str).unique().tolist()
    )

    owner_options = sorted(
        df["Owner"].dropna().astype(str).unique().tolist()
    )

    st.markdown(
        '<div class="field-label">Fuel Type</div>',
        unsafe_allow_html=True
    )

    fuel = st.selectbox(
        "Fuel Type",
        fuel_options,
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="field-label">Seller Type</div>',
        unsafe_allow_html=True
    )

    seller_type = st.selectbox(
        "Seller Type",
        seller_options,
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="field-label">Transmission</div>',
        unsafe_allow_html=True
    )

    transmission = st.selectbox(
        "Transmission",
        transmission_options,
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="field-label">Owner</div>',
        unsafe_allow_html=True
    )

    owner = st.selectbox(
        "Owner",
        owner_options,
        label_visibility="collapsed"
    )


# --------------------------------------------------
# 10. PREDICTION SECTION
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div class="section-heading">
        Get Your Price Estimate
    </div>

    <div class="section-description">
        Review your car details and click below
        to calculate its estimated price.
    </div>
    """,
    unsafe_allow_html=True
)


if st.button("Predict Car Price", key="predict_button"):

    try:

        # Validate manufacturing year
        if year < 1990 or year > 2026:
            raise ValueError(
                "Please enter a valid manufacturing year."
            )

        # Validate kilometers
        km_text = km_input.strip().replace(",", "")

        if not km_text:
            raise ValueError(
                "Please enter kilometers driven."
            )

        if not km_text.isdigit():
            raise ValueError(
                "Kilometers driven must contain digits only."
            )

        km_driven = int(km_text)

        if km_driven < 0:
            raise ValueError(
                "Kilometers driven cannot be negative."
            )

        # Validate other inputs
        if not all([
            brand,
            model_name,
            fuel,
            seller_type,
            transmission,
            owner
        ]):
            raise ValueError(
                "Please complete all car details."
            )

        # Prepare input data
        input_data = pd.DataFrame([{
            "Brand": brand,
            "Model": model_name,
            "Year": year,
            "KM_Driven": km_driven,
            "Fuel": fuel,
            "Seller_Type": seller_type,
            "Transmission": transmission,
            "Owner": owner
        }])

        logger.info(
            "Prediction requested | Brand=%s | Model=%s",
            brand,
            model_name
        )

        # Predict original price in INR
        prediction = model.predict(input_data)

        predicted_price_inr = float(prediction[0])

        if not np.isfinite(predicted_price_inr):
            raise ValueError(
                "The model returned an invalid prediction."
            )

        # Convert INR prediction into PKR
        predicted_price_pkr = (
            predicted_price_inr * INR_TO_PKR_RATE
        )

        logger.info(
            "Prediction completed | INR=%.2f | PKR=%.2f",
            predicted_price_inr,
            predicted_price_pkr
        )

        # Display result
        
        # Display result
        result_html = f"""
<div class="result-card">
    <div class="result-label">
        YOUR ESTIMATED CAR PRICE
    </div>
    <div class="result-price">
        PKR {predicted_price_pkr:,.2f}
    </div>
</div>
"""

        st.markdown(result_html, unsafe_allow_html=True)

        # Display car details summary
        st.markdown(
            '<div class="summary-heading">Your Car Details Summary</div>',
            unsafe_allow_html=True
        )

        summary1, summary2, summary3 = st.columns(3)

        with summary1:
            st.metric("Brand", brand)
            st.metric("Manufacturing Year", year)

        with summary2:
            st.metric("Car Model", model_name)
            st.metric("Fuel Type", fuel)

        with summary3:
            st.metric("Kilometers Driven", f"{km_driven:,}")
            st.metric("Transmission", transmission)

    except ValueError as error:

        logger.warning(
            "Input validation issue: %s",
            error
        )

        st.warning(str(error))

    except Exception:

        logger.exception("Prediction failed")

        st.error(
            "Sorry! The prediction could not be completed. "
            "Please check your inputs and try again."
        )
