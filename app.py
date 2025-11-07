import streamlit as st
import pandas as pd
import joblib

# --- 1. LOAD YOUR SAVED FILES ---
# Load the trained model, scaler, and column list
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

# --- 2. CREATE THE WEB APP INTERFACE ---
st.title('Customer Churn Predictor 📈')
st.write('This app predicts whether a customer will churn based on their details.')

# Create sidebar for user input
st.sidebar.header('Customer Input Features')

# --- 3. DEFINE A FUNCTION TO GET USER INPUT ---
# We use a function to gather all inputs from the sidebar
def get_user_input():
    # These are the raw features. We'll process them later.
    gender = st.sidebar.selectbox('Gender', ('Male', 'Female'))
    partner = st.sidebar.selectbox('Partner', ('Yes', 'No'))
    dependents = st.sidebar.selectbox('Dependents', ('Yes', 'No'))
    phone_service = st.sidebar.selectbox('Phone Service', ('Yes', 'No'))
    paperless_billing = st.sidebar.selectbox('Paperless Billing', ('Yes', 'No'))
    
    # These features have more than 2 options
    multiple_lines = st.sidebar.selectbox('Multiple Lines', ('No phone service', 'No', 'Yes'))
    internet_service = st.sidebar.selectbox('Internet Service', ('DSL', 'Fiber optic', 'No'))
    online_security = st.sidebar.selectbox('Online Security', ('No internet service', 'No', 'Yes'))
    online_backup = st.sidebar.selectbox('Online Backup', ('No internet service', 'No', 'Yes'))
    device_protection = st.sidebar.selectbox('Device Protection', ('No internet service', 'No', 'Yes'))
    tech_support = st.sidebar.selectbox('Tech Support', ('No internet service', 'No', 'Yes'))
    streaming_tv = st.sidebar.selectbox('Streaming TV', ('No internet service', 'No', 'Yes'))
    streaming_movies = st.sidebar.selectbox('Streaming Movies', ('No internet service', 'No', 'Yes'))
    contract = st.sidebar.selectbox('Contract', ('Month-to-month', 'One year', 'Two year'))
    payment_method = st.sidebar.selectbox('Payment Method', ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'))

    # Numerical features
    tenure = st.sidebar.slider('Tenure (months)', 0, 72, 24)
    monthly_charges = st.sidebar.number_input('Monthly Charges', 0.0, 150.0, 70.0)
    total_charges = st.sidebar.number_input('Total Charges', 0.0, 10000.0, 1500.0)

    # Store all inputs in a dictionary
    data = {
        'gender': gender,
        'Partner': partner,
        'Dependents': dependents,
        'PhoneService': phone_service,
        'PaperlessBilling': paperless_billing,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaymentMethod': payment_method,
        'tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        # SeniorCitizen was binary (0/1) in the original, so we'll treat it as 'No'/'Yes'
        'SeniorCitizen': st.sidebar.selectbox('Senior Citizen', (0, 1)) 
    }
    
    # Convert the dictionary to a pandas DataFrame
    input_df = pd.DataFrame([data])
    return input_df

# Get the user's input
input_df = get_user_input()

# Display the user input on the main page
st.subheader('User Input')
st.write(input_df)

# --- 4. PREPROCESS THE USER INPUT ---
# This is the most critical step
# We must apply the *exact same* transformations as in the notebook

# Create a copy to avoid changing the displayed input
processed_df = input_df.copy()

# a) Encode Binary 'Yes'/'No' columns
binary_cols_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
binary_cols_list = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'gender']

for col in binary_cols_list:
    processed_df[col] = processed_df[col].map(binary_cols_map)

# b) One-Hot Encode categorical columns
# We use pd.get_dummies just like in the notebook
categorical_cols = [
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
    'Contract', 'PaymentMethod'
]
processed_df = pd.get_dummies(processed_df, columns=categorical_cols, drop_first=True)

# c) Reindex columns
# This is the MAGIC step!
# It ensures our app's DataFrame has the *exact* same columns as the model was trained on.
# Any missing columns (e.g., 'Contract_Two year' if user chose 'One year') are added and filled with 0.
processed_df = processed_df.reindex(columns=model_columns, fill_value=0)

# d) Scale numerical features
# Use the *loaded scaler* (fitted on training data)
cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
processed_df[cols_to_scale] = scaler.transform(processed_df[cols_to_scale])


# --- 5. MAKE PREDICTIONS & DISPLAY RESULTS ---
if st.sidebar.button('Predict Churn'):
    # Make prediction (probability)
    # We want predict_proba to get the *confidence*
    # [:, 1] gives the probability of class 1 (Churn)
    churn_probability = model.predict_proba(processed_df)[:, 1][0]
    churn_prediction = model.predict(processed_df)[0]

    st.subheader('Prediction Result')
    
    # Display the result
    if churn_prediction == 1:
        st.error(f'This customer is LIKELY TO CHURN (Probability: {churn_probability:.2%})')
    else:
        st.success(f'This customer is LIKELY TO STAY (Probability of Churn: {churn_probability:.2%})')