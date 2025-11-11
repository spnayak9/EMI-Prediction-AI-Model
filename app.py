import streamlit as st
import joblib
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="EMIPredict AI", layout="wide")

# --- Model paths ---
CLF_PATH = "RandomForest_Classifier_SMOTE_Tuning.pkl"
REG_PATH = "RandomForest_Regressor_BestParams.pkl"

# --- Load dataset to fit encoders (you should replace with saved encoders in production) ---
df = pd.read_csv("cleaned_emi_dataset.csv")

# --- Build per-column LabelEncoder dictionary and defaults for unseen values ---
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
label_encoders = {}
encoder_default_encoded = {}  # store a safe default encoded value for unseen categories

for col in categorical_cols:
    le = LabelEncoder()
    # convert to string and fill NaN so encoder has consistent classes
    col_series = df[col].astype(str).fillna("Missing")
    le.fit(col_series)
    label_encoders[col] = le
    # compute a safe default (most frequent) mapped to encoded int
    try:
        most_freq = col_series.mode().iloc[0]
    except Exception:
        most_freq = le.classes_[0]
    encoder_default_encoded[col] = int(le.transform([most_freq])[0])

# --- Utility: build input df for model using encoders ---
def build_input_df_for_model(user_inputs, model, label_encoders, is_classifier=False):
    """
    Build DataFrame with same feature columns used by the model.
    Encodes categorical columns using the provided label_encoders dict.
    Unseen categorical values map to the encoder's default (most frequent).
    """
    # Determine feature names from model if available, otherwise fallback to known list
    if hasattr(model, "feature_names_in_"):
        feature_names = list(model.feature_names_in_)
    else:
        feature_names = [
            'age', 'gender', 'marital_status', 'education', 'monthly_salary',
            'employment_type', 'years_of_employment', 'company_type', 'house_type',
            'monthly_rent', 'family_size', 'dependents', 'school_fees',
            'college_fees', 'travel_expenses', 'groceries_utilities',
            'other_monthly_expenses', 'existing_loans', 'current_emi_amount',
            'credit_score', 'bank_balance', 'emergency_fund', 'emi_scenario',
            'requested_amount', 'requested_tenure'
        ]
        # regression model expects emi_eligibility as an input in your original code
        if not is_classifier:
            if 'emi_eligibility' not in feature_names:
                feature_names.append('emi_eligibility')

    row = {}
    for col in feature_names:
        if col in user_inputs:
            val = user_inputs[col]
            # if this is a categorical column we have an encoder for -> encode it
            if col in label_encoders:
                # transform using the encoder, handling unseen values
                try:
                    encoded = label_encoders[col].transform([str(val)])[0]
                except ValueError:
                    # unseen category -> use default encoded value (most frequent)
                    encoded = encoder_default_encoded[col]
                row[col] = encoded
            else:
                # numeric or not categorical -> use as-is (ensure numeric types)
                row[col] = val
        else:
            # missing input -> supply default (0 or encoder default for categorical)
            if col in label_encoders:
                row[col] = encoder_default_encoded[col]
            else:
                row[col] = 0

    input_df = pd.DataFrame([row], columns=feature_names)
    return input_df

# --- Page UI ---
st.title("EMIPredict AI — Financial Risk Assessment")
st.sidebar.title("Go to")
page = st.sidebar.radio("", ["EMI Eligibility", "Max EMI Calculator"])

# --- Load models ---
clf = None
reg = None
try:
    with open(CLF_PATH, "rb") as f:
        clf = joblib.load(f)
except FileNotFoundError:
    st.error(f"Classification model not found at {CLF_PATH}. Please train the model and save it.")
except Exception as e:
    st.error(f"Error loading classification model: {e}")

try:
    with open(REG_PATH, "rb") as f:
        reg = joblib.load(f)
except FileNotFoundError:
    st.error(f"Regression model not found at {REG_PATH}. Please train the model and save it.")
except Exception as e:
    st.error(f"Error loading regression model: {e}")

# --- Helper to get choices for selectbox from encoder classes (preserve order) ---
def choices_for(col):
    if col in label_encoders:
        return list(label_encoders[col].classes_)
    else:
        return []

# --- EMI Eligibility (classification) page ---
if page == "EMI Eligibility":
    st.header("EMI Eligibility Prediction")
    st.write("Check whether you are eligible for EMI based on your financial details.")

    # Input fields (categorical selectboxes use encoder classes)
    age = st.number_input("Enter Age", min_value=18, max_value=70, value=30)
    gender = st.selectbox("Select Gender", choices_for('gender'))
    marital_status = st.selectbox("Select Marital Status", choices_for('marital_status'))
    education = st.selectbox("Select Education Level", choices_for('education'))
    monthly_salary = st.number_input("Enter Monthly Salary (₹)", min_value=0.0, value=40000.0)
    employment_type = st.selectbox("Select Employment Type", choices_for('employment_type'))
    years_of_employment = st.number_input("Enter Years of Employment", min_value=0.0, value=5.0)
    company_type = st.selectbox("Select Company Type", choices_for('company_type'))
    house_type = st.selectbox("Select House Type", choices_for('house_type'))
    monthly_rent = st.number_input("Enter Monthly Rent (₹)", min_value=0.0, value=0.0)
    family_size = st.number_input("Enter Family Size", min_value=1, value=3)
    dependents = st.number_input("Enter Number of Dependents", min_value=0, value=2)
    school_fees = st.number_input("Enter School Fees (₹)", min_value=0.0, value=0.0)
    college_fees = st.number_input("Enter College Fees (₹)", min_value=0.0, value=0.0)
    travel_expenses = st.number_input("Enter Travel Expenses (₹)", min_value=0.0, value=0.0)
    groceries_utilities = st.number_input("Enter Groceries & Utilities Expenses (₹)", min_value=0.0, value=0.0)
    other_monthly_expenses = st.number_input("Enter Other Monthly Expenses (₹)", min_value=0.0, value=0.0)
    existing_loans = st.selectbox("Existing Loans?", choices_for('existing_loans'))
    current_emi_amount = st.number_input("Enter Current EMI Amount (₹)", min_value=0.0, value=0.0)
    credit_score = st.number_input("Enter Credit Score", min_value=0.0, value=700.0)
    bank_balance = st.number_input("Enter Bank Balance (₹)", min_value=0.0, value=100000.0)
    emergency_fund = st.number_input("Enter Emergency Fund (₹)", min_value=0.0, value=50000.0)
    emi_scenario = st.selectbox("Select EMI Scenario", choices_for('emi_scenario'))
    requested_amount = st.number_input("Enter Requested Loan Amount (₹)", min_value=0.0, value=200000.0)
    requested_tenure = st.number_input("Enter Requested Loan Tenure (months)", min_value=1, value=24)

    user_inputs_clf = {
        'age': age,
        'gender': gender,
        'marital_status': marital_status,
        'education': education,
        'monthly_salary': monthly_salary,
        'employment_type': employment_type,
        'years_of_employment': years_of_employment,
        'company_type': company_type,
        'house_type': house_type,
        'monthly_rent': monthly_rent,
        'family_size': family_size,
        'dependents': dependents,
        'school_fees': school_fees,
        'college_fees': college_fees,
        'travel_expenses': travel_expenses,
        'groceries_utilities': groceries_utilities,
        'other_monthly_expenses': other_monthly_expenses,
        'existing_loans': existing_loans,
        'current_emi_amount': current_emi_amount,
        'credit_score': credit_score,
        'bank_balance': bank_balance,
        'emergency_fund': emergency_fund,
        'emi_scenario': emi_scenario,
        'requested_amount': requested_amount,
        'requested_tenure': requested_tenure,
    }

    if st.button("Predict Eligibility"):
        if clf is None:
            st.error("Eligibility model not loaded.")
        else:
            X_clf = build_input_df_for_model(user_inputs_clf, clf, label_encoders, is_classifier=True)
            try:
                pred_encoded = clf.predict(X_clf)[0]
                # inverse transform using emi_eligibility encoder
                if 'emi_eligibility' in label_encoders:
                    pred_label = label_encoders['emi_eligibility'].inverse_transform([int(pred_encoded)])[0]
                else:
                    # fallback, if emi_eligibility encoder missing
                    pred_label = str(pred_encoded)

                if hasattr(clf, "predict_proba"):
                    proba = clf.predict_proba(X_clf)
                    confidence = float(proba.max())
                else:
                    confidence = 0.0

                if pred_label == 'Eligible':
                    st.success(f"Eligible for EMI (Prediction: **{pred_label}**) (confidence: {confidence:.2f})")
                elif pred_label == 'Not_Eligible':
                    st.error(f"Not eligible for EMI (Prediction: **{pred_label}**) (confidence: {confidence:.2f})")
                else:
                    st.warning(f"EMI Eligibility: **{pred_label}** (confidence: {confidence:.2f})")
            except Exception as e:
                st.error(f"Classifier prediction failed: {e}")

# --- Max EMI (regression) page ---
if page == "Max EMI Calculator":
    st.header("Maximum Safe EMI Amount")
    st.write("Estimate maximum safe monthly EMI based on your financial details.")

    age = st.number_input("Enter Age", min_value=18, max_value=70, value=30, key="age2")
    gender = st.selectbox("Select Gender", choices_for('gender'), key="gender2")
    marital_status = st.selectbox("Select Marital Status", choices_for('marital_status'), key="marital_status2")
    education = st.selectbox("Select Education Level", choices_for('education'), key="education2")
    monthly_salary = st.number_input("Enter Monthly Salary (₹)", min_value=0.0, value=40000.0, key="monthly_salary2")
    employment_type = st.selectbox("Select Employment Type", choices_for('employment_type'), key="employment_type2")
    years_of_employment = st.number_input("Enter Years of Employment", min_value=0.0, value=5.0, key="years_of_employment2")
    company_type = st.selectbox("Select Company Type", choices_for('company_type'), key="company_type2")
    house_type = st.selectbox("Select House Type", choices_for('house_type'), key="house_type2")
    monthly_rent = st.number_input("Enter Monthly Rent (₹)", min_value=0.0, value=0.0, key="monthly_rent2")
    family_size = st.number_input("Enter Family Size", min_value=1, value=3, key="family_size2")
    dependents = st.number_input("Enter Number of Dependents", min_value=0, value=2, key="dependents2")
    school_fees = st.number_input("Enter School Fees (₹)", min_value=0.0, value=0.0, key="school_fees2")
    college_fees = st.number_input("Enter College Fees (₹)", min_value=0.0, value=0.0, key="college_fees2")
    travel_expenses = st.number_input("Enter Travel Expenses (₹)", min_value=0.0, value=0.0, key="travel_expenses2")
    groceries_utilities = st.number_input("Enter Groceries & Utilities Expenses (₹)", min_value=0.0, value=0.0, key="groceries_utilities2")
    other_monthly_expenses = st.number_input("Enter Other Monthly Expenses (₹)", min_value=0.0, value=0.0, key="other_monthly_expenses2")
    existing_loans = st.selectbox("Existing Loans?", choices_for('existing_loans'), key="existing_loans2")
    current_emi_amount = st.number_input("Enter Current EMI Amount (₹)", min_value=0.0, value=0.0, key="current_emi_amount2")
    credit_score = st.number_input("Enter Credit Score", min_value=0.0, value=700.0, key="credit_score2")
    bank_balance = st.number_input("Enter Bank Balance (₹)", min_value=0.0, value=100000.0, key="bank_balance2")
    emergency_fund = st.number_input("Enter Emergency Fund (₹)", min_value=0.0, value=50000.0, key="emergency_fund2")
    emi_scenario = st.selectbox("Select EMI Scenario", choices_for('emi_scenario'), key="emi_scenario2")
    requested_amount = st.number_input("Enter Requested Loan Amount (₹)", min_value=0.0, value=200000.0, key="requested_amount2")
    requested_tenure = st.number_input("Enter Requested Loan Tenure (months)", min_value=1, value=24, key="requested_tenure2")
    emi_eligibility = st.selectbox("Select EMI Eligibility", choices_for('emi_eligibility'), key="emi_eligibility2")

    user_inputs_reg = {
        'age': age,
        'gender': gender,
        'marital_status': marital_status,
        'education': education,
        'monthly_salary': monthly_salary,
        'employment_type': employment_type,
        'years_of_employment': years_of_employment,
        'company_type': company_type,
        'house_type': house_type,
        'monthly_rent': monthly_rent,
        'family_size': family_size,
        'dependents': dependents,
        'school_fees': school_fees,
        'college_fees': college_fees,
        'travel_expenses': travel_expenses,
        'groceries_utilities': groceries_utilities,
        'other_monthly_expenses': other_monthly_expenses,
        'existing_loans': existing_loans,
        'current_emi_amount': current_emi_amount,
        'credit_score': credit_score,
        'bank_balance': bank_balance,
        'emergency_fund': emergency_fund,
        'emi_scenario': emi_scenario,
        'requested_amount': requested_amount,
        'requested_tenure': requested_tenure,
        'emi_eligibility': emi_eligibility,
    }

    if st.button("Predict Max EMI"):
        if reg is None:
            st.error("Regressor model not loaded.")
        else:
            X_reg = build_input_df_for_model(user_inputs_reg, reg, label_encoders, is_classifier=False)
            try:
                max_emi = reg.predict(X_reg)[0]
                st.success(f"Estimated maximum safe EMI per month: ₹{round(float(max_emi),2)}")
            except Exception as e:
                st.error(f"Regressor prediction failed: {e}")

st.sidebar.markdown(
    "This project builds a financial risk assessment platform using Machine Learning and Streamlit. It predicts:\n"
    "- EMI Eligibility (Classification)\n- Maximum EMI Amount (Regression)"
)
