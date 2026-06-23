import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE SETTINGS
# =========================

st.set_page_config(
    page_title="Smart Employee Attrition Analyzer",
    page_icon="📊",
    layout="centered"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    color: #1f3c88;
    text-align: center;
}

h2, h3 {
    color: #23395d;
}

.result-leave {
    background-color: #ffe5e5;
    color: #b30000;
    padding: 18px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
    text-align: center;
}

.result-stay {
    background-color: #e6ffe6;
    color: #006600;
    padding: 18px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: bold;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD FILES
# =========================

models = joblib.load("all_models.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")
results_df = joblib.load("results_df.pkl")

# =========================
# TITLE
# =========================

st.markdown(
    "<h1>Smart Employee Attrition Analyzer</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style='text-align:center;font-size:18px'>
    AI-powered system for predicting employee attrition using
    multiple machine learning models.
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

# =========================
# MODEL COMPARISON
# =========================

st.subheader("📈 Model Performance Comparison")

st.dataframe(results_df)

# =========================
# MODEL SELECTION
# =========================

st.subheader("🤖 Select Machine Learning Model")

selected_model_name = st.selectbox(
    "Choose a model",
    list(models.keys())
)

# =========================
# INPUT SECTION
# =========================

st.subheader("📝 Enter Employee Information")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=65,
    value=30
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=20000,
    value=4000
)

distance = st.number_input(
    "Distance From Home",
    min_value=1,
    max_value=50,
    value=10
)

years = st.number_input(
    "Years At Company",
    min_value=0,
    max_value=40,
    value=5
)

job_satisfaction = st.slider(
    "Job Satisfaction",
    1, 4, 2
)

environment_satisfaction = st.slider(
    "Environment Satisfaction",
    1, 4, 2
)

work_life_balance = st.slider(
    "Work Life Balance",
    1, 4, 2
)

overtime = st.selectbox(
    "OverTime",
    ["No", "Yes"]
)

# =========================
# PREDICTION
# =========================

if st.button("🔮 Predict"):

    input_data = {feature: 0 for feature in feature_names}

    if "Age" in input_data:
        input_data["Age"] = age

    if "MonthlyIncome" in input_data:
        input_data["MonthlyIncome"] = monthly_income

    if "DistanceFromHome" in input_data:
        input_data["DistanceFromHome"] = distance

    if "YearsAtCompany" in input_data:
        input_data["YearsAtCompany"] = years

    if "JobSatisfaction" in input_data:
        input_data["JobSatisfaction"] = job_satisfaction

    if "EnvironmentSatisfaction" in input_data:
        input_data["EnvironmentSatisfaction"] = environment_satisfaction

    if "WorkLifeBalance" in input_data:
        input_data["WorkLifeBalance"] = work_life_balance

    if "OverTime" in input_data:
        input_data["OverTime"] = 1 if overtime == "Yes" else 0

    input_df = pd.DataFrame([input_data])

    input_df = input_df[feature_names]

    input_scaled = scaler.transform(input_df)

    model = models[selected_model_name]

    prediction = model.predict(input_scaled)[0]

    st.write("")

    if prediction == 1:

        st.markdown(
            """
            <div class='result-leave'>
            ⚠️ Prediction: Employee is likely to leave the company.
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class='result-stay'>
            ✅ Prediction: Employee is likely to stay in the company.
            </div>
            """,
            unsafe_allow_html=True
        )

# =========================
# FOOTER
# =========================

st.markdown("---")

st.markdown(
    """
    <div style='text-align:center'>
    Developed for Machine Learning Model Comparison Web Application
    </div>
    """,
    unsafe_allow_html=True
)
