from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# 1. Change the title and colours here.
st.set_page_config(page_title="Telecom | Churn prediction", page_icon="📶", layout="wide")
st.title("Customer :blue[churn prediction]")
st.write("Choose an example or edit the customer details to see the prediction change.")

# 2. Load the trained model and preprocessing tools once.
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name("churn_model.joblib"))

try:
    bundle = load_model()
except FileNotFoundError:
    st.error("Place churn_model.joblib in the same folder as this Python file.")
    st.stop()

model = bundle["model"]

# 3. Put the inputs on the left and the result on the right.
profile, result = st.columns([3, 2], gap="medium")
customer = {}
yes_no = ["No", "Yes"]
extras = {
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Technical support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"
}

with profile, st.container(border=True):
    st.subheader("Customer profile")
    a, b = st.columns(2)
    new = a.button("New customer", width="stretch")
    long_term = b.button("Long-term customer", width="stretch")

    # Each widget has a key. Setting these keys fills in the example.
    if new or long_term or "Contract" not in st.session_state:
        st.session_state.Contract = "Two year" if long_term else "Month-to-month"
        st.session_state.tenure = 72 if long_term else 2
        st.session_state.MonthlyCharges = 42.10 if long_term else 70.70
        st.session_state.TotalCharges = 2962.00 if long_term else 151.65
        st.session_state.PaymentMethod = "Bank transfer (automatic)" if long_term else "Electronic check"
        st.session_state.PaperlessBilling = "No" if long_term else "Yes"
        st.session_state.PhoneService = "No" if long_term else "Yes"
        st.session_state.MultipleLines = "No"
        st.session_state.InternetService = "DSL" if long_term else "Fiber optic"
        st.session_state.gender = "Male" if long_term else "Female"
        st.session_state.Partner = "Yes" if long_term else "No"
        st.session_state.Dependents = "No"
        st.session_state.SeniorCitizen = "No"
        for name in extras:
            included = long_term and name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection"]
            st.session_state[name] = "Yes" if included else "No"

    billing, services, household = st.tabs(["Plan & billing", "Services", "Household"])
    with billing:
        left, right = st.columns(2)
        plans = ["Month-to-month", "One year", "Two year"]
        payments = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        customer["Contract"] = left.selectbox("Contract", plans, key="Contract")
        customer["tenure"] = left.number_input("Tenure (months)", 0, 72, key="tenure")
        customer["MonthlyCharges"] = left.number_input("Monthly charges ($)", 0.0, key="MonthlyCharges")
        customer["PaymentMethod"] = right.selectbox("Payment method", payments, key="PaymentMethod")
        customer["PaperlessBilling"] = right.selectbox("Paperless billing", yes_no, key="PaperlessBilling")
        customer["TotalCharges"] = right.number_input("Total charges ($)", 0.0, key="TotalCharges")

    with services:
        customer["PhoneService"] = st.selectbox("Phone service", yes_no, key="PhoneService")
        if customer["PhoneService"] == "Yes":
            customer["MultipleLines"] = st.selectbox("Multiple lines", yes_no, key="MultipleLines")
        else:
            customer["MultipleLines"] = "No phone service"

        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="InternetService")
        customer["InternetService"] = internet
        for name, label in extras.items():
            if internet == "No":
                customer[name] = "No internet service"
            else:
                customer[name] = st.selectbox(label, yes_no, key=name)

    with household:
        customer["gender"] = st.selectbox("Gender", ["Female", "Male"], key="gender")
        senior = st.selectbox("Senior citizen", yes_no, key="SeniorCitizen")
        customer["SeniorCitizen"] = 1 if senior == "Yes" else 0
        customer["Partner"] = st.selectbox("Has a partner", yes_no, key="Partner")
        customer["Dependents"] = st.selectbox("Has dependents", yes_no, key="Dependents")

with result, st.container(border=True):
    st.subheader("Prediction")
    if customer["tenure"] == 0 and customer["TotalCharges"] != 0:
        st.warning("For zero months of service, set total charges to 0.")
        st.stop()
    if customer["PhoneService"] == "No" and internet != "DSL":
        st.warning("In Services, choose DSL or enable phone service to match the dataset.")
        st.stop()
    if not 18.25 <= customer["MonthlyCharges"] <= 118.75 or customer["TotalCharges"] > 8684.80:
        st.warning("These charges are outside the range in the training dataset.")

    # 4. Use the same column order, encoders and scaler as the notebook.
    row = pd.DataFrame([customer])[bundle["features"]]
    for column, encoder in bundle["encoders"].items():
        row[column] = encoder.transform(row[column])
    numbers = bundle["numerical_columns"]
    row[numbers] = bundle["scaler"].transform(row[numbers])

    # 5. Predict the class and look up the score for class 1 (left).
    prediction = model.predict(row)[0]
    churn_column = list(model.classes_).index(1)
    score = float(model.predict_proba(row)[0, churn_column])

    st.metric("Churn score", f"{score:.1%}")
    st.progress(score)
    if prediction == 1:
        st.error("Likely to leave")
        st.caption(f"{customer['Contract']} · {customer['tenure']} months · ${customer['MonthlyCharges']:.2f}/mo")
        st.write("Ask about service issues and check whether the plan fits the customer’s needs.")
    else:
        st.success("Likely to stay")
        st.caption(f"{customer['Contract']} · {customer['tenure']} months · ${customer['MonthlyCharges']:.2f}/mo")
        st.write("Continue normal support and check in before renewal.")
    st.caption("The score is a model estimate. It has not been calibrated as a probability.")

with st.expander("About the model"):
    st.write("Random Forest uses 19 inputs. SMOTENC balanced the training data only.")
    st.write("Test accuracy was 76.37%. The model identified 224 of 374 customers who left.")
st.caption("Mohd Aamir · [View project on GitHub](https://github.com/Aamir-Khan378/Customer-Churn-Prediction-in-Telecom-Industry)")
