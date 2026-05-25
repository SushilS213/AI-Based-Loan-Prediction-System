# ---------------- IMPORTS ----------------
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Loan Prediction",
    page_icon="💰",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("Logistic.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("colums.pkl")

# ---------------- CSS ----------------
st.markdown("""
<style>

/* Background */
.stApp{
    background: #313E17;
    color:white;
}

/* Main Heading */
.main-title{
    text-align:center;
    font-size:48px;
    font-weight:bold;
    color:#38bdf8;
    margin-bottom:10px;
}

/* Subtitle */
.sub-title{
    text-align:center;
    font-size:20px;
    color:#cbd5e1;
    margin-bottom:30px;
}

/* Input Container */
.block-container{
    padding-top:2rem;
}

/* Cards */
[data-testid="stVerticalBlock"] > div{
    background: rgba(255,255,255,0.05);
    padding:18px;
    border-radius:18px;
    border:1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(8px);
}

/* Labels */
label{
    color:white !important;
    font-weight:600 !important;
}

/* Button */
.stButton>button{
    width:100%;
    height:60px;
    border:none;
    border-radius:15px;
    background: linear-gradient(to right,#06b6d4,#3b82f6);
    color:white;
    font-size:22px;
    font-weight:bold;
    transition:0.3s;
}

.stButton>button:hover{
    transform:scale(1.02);
    background: linear-gradient(to right,#0284c7,#2563eb);
}

/* Select Box */
div[data-baseweb="select"]{
    border-radius:12px;
    color:black;
}

/* Inputs */
input{
    border-radius:12px !important;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background:#313E17;
}

/* Success */
.stSuccess{
    border-radius:15px;
}

/* Error */
.stError{
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🏦 Loan Prediction System")

st.sidebar.info("""
This AI model predicts loan approval status.

Technologies Used:
- Python
- Streamlit
- Logistic Regression
- Scikit-learn
""")

# ---------------- TITLE ----------------
st.markdown(
    "<div class='main-title'>💰 AI Loan Prediction</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Fast • Smart • Accurate Loan Approval Prediction</div>",
    unsafe_allow_html=True
)

# ---------------- ROW 1 ----------------
col1, col2, col3 = st.columns(3)

with col1:
    Applicant_Income = st.number_input(
        "Applicant Income",
        2009, 19988, 5000
    )

with col2:
    Coapplicant_Income = st.number_input(
        "Coapplicant Income",
        1, 9996, 2000
    )

with col3:
    Age = st.slider(
        "Age",
        21, 59, 30
    )

# ---------------- ROW 2 ----------------
col4, col5, col6 = st.columns(3)

with col4:
    Employment_Status = st.selectbox(
        "Employment Status",
        ["Salaried", "Self-employed", "Unemployed"]
    )

with col5:
    Marital_Status = st.selectbox(
        "Marital Status",
        ["Single", "Married"]
    )

with col6:
    Gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

# ---------------- ROW 3 ----------------
col7, col8, col9 = st.columns(3)

with col7:
    Credit_Score = st.slider(
        "Credit Score",
        550, 799, 700
    )

with col8:
    Existing_Loans = st.selectbox(
        "Existing Loans",
        [0,1,2,3,4]
    )

with col9:
    Dependents = st.selectbox(
        "Dependents",
        [0,1,2,3]
    )

# ---------------- ROW 4 ----------------
col10, col11, col12 = st.columns(3)

with col10:
    Savings = st.number_input(
        "Savings",
        65, 19996, 5000
    )

with col11:
    Collateral_Value = st.number_input(
        "Collateral Value",
        36, 49954, 10000
    )

with col12:
    Loan_Amount = st.number_input(
        "Loan Amount",
        1015, 39995, 15000
    )

# ---------------- ROW 5 ----------------
col13, col14, col15 = st.columns(3)

with col13:
    Loan_Term = st.selectbox(
        "Loan Term",
        [12,24,36,48,60,72,84]
    )

with col14:
    Property_Area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

with col15:
    Education_Level = st.selectbox(
        "Education Level",
        ["Graduate", "Not Graduate"]
    )

# ---------------- ROW 6 ----------------
col16, col17, col18 = st.columns(3)

with col16:
    Loan_Purpose = st.selectbox(
        "Loan Purpose",
        ["Personal", "Business", "Education", "Home", "Car"]
    )

with col17:
    Employer_Category = st.selectbox(
        "Employer Category",
        ["Private", "Government", "Business"]
    )

with col18:
    DTI_Ratio = st.slider(
        "DTI Ratio",
        0.10, 0.60, 0.30
    )

# ---------------- BUTTON ----------------
st.write("")

if st.button("🔍 Predict Loan Status"):

    raw_input = {

        "Applicant_Income": Applicant_Income,
        "Coapplicant_Income": Coapplicant_Income,
        "Age": Age,
        "Dependents": Dependents,
        "Credit_Score": Credit_Score,
        "Existing_Loans": Existing_Loans,
        "DTI_Ratio": DTI_Ratio,
        "Savings": Savings,
        "Collateral_Value": Collateral_Value,
        "Loan_Amount": Loan_Amount,
        "Loan_Term": Loan_Term,

        "Employment_Status_" + Employment_Status:1,
        "Marital_Status_" + Marital_Status:1,
        "Loan_Purpose_" + Loan_Purpose:1,
        "Property_Area_" + Property_Area:1,
        "Education_Level_" + Education_Level:1,
        "Gender_" + Gender:1,
        "Employer_Category_" + Employer_Category:1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)

    st.write("")

    if prediction[0] == 1:
        st.success("✅ Congratulations! Loan Approved")
    else:
        st.error("❌ Sorry! Loan Rejected")