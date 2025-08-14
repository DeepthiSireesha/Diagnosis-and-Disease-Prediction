import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import datetime

# Set page config for a wider layout, custom theme, and title
st.set_page_config(
    layout="wide",
    page_title="Healthcare Disease Prediction & Insights",
    initial_sidebar_state="auto",
    menu_items={
        'Get Help': 'https://www.google.com',
        'Report a bug': "https://www.google.com",
        'About': "# This is a prototype healthcare app!"
    }
)

# Custom CSS for a more appealing look
st.markdown("""
    <style>
    .main {
        background-color: #e8f5e9; /* Light green-ish background */
        padding: 20px;
    }
    .stApp {
        background-color: #e8f5e9;
    }
    .stButton>button {
        background-color: #28a745; /* Darker green */
        color: white;
        border-radius: 12px;
        padding: 12px 25px;
        font-size: 18px;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 4px 4px 8px rgba(0,0,0,0.3);
        cursor: pointer;
    }
    .stButton>button:hover {
        background-color: #218838; /* Even darker green on hover */
        box-shadow: 6px 6px 12px rgba(0,0,0,0.4);
        transform: translateY(-2px); /* Slight lift effect */
    }
    h1 {
        color: #00796b; /* Teal for main title */
        text-align: center;
        font-size: 3.5em; /* Larger font */
        margin-bottom: 0.6em;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        animation: fadeInDown 1s ease-out; /* Simple animation */
    }
    h2 {
        color: #00564e; /* Darker teal for subheadings */
        font-size: 2.2em;
        border-bottom: 3px solid #00564e;
        padding-bottom: 12px;
        margin-top: 2.5em;
        text-align: center;
        animation: fadeInUp 1s ease-out;
    }
    h3 {
        color: #00695c; /* Mid teal for section headers */
        font-size: 1.8em;
        margin-top: 2em;
        text-align: left;
        padding-left: 10px;
        border-left: 5px solid #00796b;
    }
    h4 { /* Added for personal, admission, hospital details */
        color: #00897b;
        font-size: 1.4em;
        margin-top: 1.5em;
        margin-bottom: 0.8em;
        font-weight: bold;
    }
    .stTextInput>div>div>input, .stSelectbox>div>div>div, .stNumberInput>div>div>input {
        border-radius: 10px;
        border: 2px solid #a7d9c6; /* Greenish border */
        padding: 10px;
        box-shadow: inset 0 2px 5px rgba(0,0,0,0.1);
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .stTextInput>div>div>input:focus, .stSelectbox>div>div>div:focus-within, .stNumberInput>div>div>input:focus {
        border-color: #00796b; /* Darker green on focus */
        box-shadow: 0 0 0 3px rgba(0,121,107,0.3); /* Focus ring */
        outline: none;
    }
    .prediction-success {
        background-color: #d4edda; /* Light green for success message */
        color: #155724; /* Dark green text */
        padding: 20px;
        border-radius: 15px;
        border: 2px solid #28a745;
        text-align: center;
        font-size: 1.5em; /* Larger font */
        font-weight: bold;
        margin-top: 30px;
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
        display: flex; /* For icon alignment */
        align-items: center;
        justify-content: center;
        gap: 15px; /* Space between icon and text */
    }
    .prediction-success .icon {
        font-size: 1.8em;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size:1.3rem; /* Larger tab labels */
        font-weight: bold;
        color: #00564e;
    }
    .stExpander {
        border: 1px solid #c8e6c9; /* Light green border for expanders */
        border-radius: 10px;
        padding: 10px;
        background-color: #f7fcf7; /* Very light green background */
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        margin-bottom: 15px;
    }
    /* Keyframe animations */
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """, unsafe_allow_html=True)


# --- 1. Load Data ---
@st.cache_data # Cache the data loading for better performance
def load_data():
    try:
        df = pd.read_csv('Disease dataset.csv')
        df.columns = df.columns.str.strip()
        return df
    except FileNotFoundError:
        st.error("Error: 'Disease dataset.csv' not found. Please ensure the file is in the same directory as the app.")
        return pd.DataFrame()

data = load_data()

if data.empty:
    st.stop()

# --- 2. Preprocessing & Model Training (Targeting Test_Results) ---
@st.cache_resource # Cache the model training for better performance
def train_model(dataframe):
    # Drop Name, Doctor, Hospital, and Date columns for simplicity in this model
    # Medical_Condition is now a feature, Test_Results is the target
    df_model = dataframe.drop(columns=['Name', 'Doctor', 'Hospital', 'Date_of_Admission', 'DischargeDate'])

    # Identify features (X) and target (y)
    X = df_model.drop('Test_Results', axis=1) # Test_Results is now the target
    y = df_model['Test_Results']             # New target variable

    # Handle numerical columns which might be read as objects (e.g., due to mixed types)
    # Ensure 'BillingAmount' and 'Room_Number' are numeric
    X['BillingAmount'] = pd.to_numeric(X['BillingAmount'], errors='coerce')
    X['Room_Number'] = pd.to_numeric(X['Room_Number'], errors='coerce')

    # Impute missing numerical values with the mean (simple imputation)
    for col in X.select_dtypes(include=['number']).columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].mean())

    # Identify categorical and numerical features for preprocessing
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=['number']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                     ('classifier', RandomForestClassifier(random_state=42))])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_pipeline.fit(X_train, y_train)

    y_pred = model_pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    st.sidebar.info(f"✨ Model Accuracy: **{accuracy:.2f}**")

    return model_pipeline, X.columns, preprocessor

model, feature_columns, preprocessor_fitted = train_model(data)

# --- 3. Streamlit UI Layout ---
st.markdown("<h1><span style='color:#00796b;'>⚕️</span> Healthcare Insights & Test Result Prediction <span style='color:#00796b;'>⚕️</span></h1>", unsafe_allow_html=True)
st.markdown("<h2 style='text-align: center; color: #333;'>Predict Test Results and Explore Patient Data</h2>", unsafe_allow_html=True)

st.markdown("---") # Visual separator

# --- Main Page for User Input and Prediction ---
st.markdown("### 📝 Enter Patient Information")
st.write("Fill in the details below to predict the patient's Test Results.")

with st.form("prediction_form_main"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<h4>Personal Details</h4>", unsafe_allow_html=True)
        name = st.text_input("Patient Name", "John Doe")
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        gender = st.selectbox("Gender", data['Gender'].unique())
        blood_type = st.selectbox("Blood Type", data['Blood Type'].unique())

    with col2:
        st.markdown("<h4>Admission & Care Details</h4>", unsafe_allow_html=True)
        admission_type = st.selectbox("Admission Type", data['Admission_Type'].unique())
        medical_condition = st.selectbox("Medical Condition", data['Medical_Condition'].unique()) # Re-added as input
        date_admission = st.date_input("Date of Admission", datetime.date(2023, 1, 1))
        discharge_date = st.date_input("Discharge Date", datetime.date(2023, 1, 5))
        medication = st.selectbox("Medication Prescribed", data['Medication'].unique())

    with col3:
        st.markdown("<h4>Hospital & Billing Details</h4>", unsafe_allow_html=True)
        doctor = st.text_input("Attending Doctor", "Dr. Smith")
        hospital = st.text_input("Hospital Name", "City General Hospital")
        insurance_provider = st.selectbox("Insurance Provider", data['Insurance_Provider'].unique())
        billing_amount = st.number_input("Billing Amount ($)", min_value=0.0, value=15000.0)
        room_number = st.number_input("Room Number", min_value=1, value=101)


    length_of_stay = (discharge_date - date_admission).days
    if length_of_stay < 0:
        st.warning("Discharge date cannot be before admission date. Length of stay will be 0.")
        length_of_stay = 0

    st.markdown("---")
    predict_button = st.form_submit_button("🩺 Predict Test Result")

# --- Prediction Logic (now displaying in main area) ---
if predict_button:
    # Prepare the input data for prediction. Columns must match X used in training.
    input_data = pd.DataFrame([[
        age, gender, blood_type, medical_condition, insurance_provider, # medical_condition added back
        billing_amount, room_number, admission_type, medication
    ]], columns=[
        'Age', 'Gender', 'Blood Type', 'Medical_Condition', 'Insurance_Provider',
        'BillingAmount', 'Room_Number', 'Admission_Type', 'Medication'
    ])

    input_data['BillingAmount'] = pd.to_numeric(input_data['BillingAmount'], errors='coerce')
    input_data['Room_Number'] = pd.to_numeric(input_data['Room_Number'], errors='coerce')

    try:
        prediction = model.predict(input_data)[0]
        st.markdown(f"<div class='prediction-success'><span class='icon'>✅</span> Predicted Test Result: <strong>{prediction}</strong></div>", unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error during prediction: {e}. Please check inputs.")

st.markdown("---") # Visual separator

# --- Data Visualizations ---
st.markdown("### 📊 Data Visualizations")
st.write("Explore key insights from the healthcare dataset using the interactive charts below. Click on a section to expand and view the graph.")

# Tabs for different visualizations with expanders for each chart
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Medical Condition", "Gender Proportion", "Age Distribution", "Billing vs. Age", "Billing by Condition"])

with tab1:
    with st.expander("Click to view: Count of Patients by Medical Condition"):
        st.subheader("Count of Patients by Medical Condition")
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.countplot(data=data, x='Medical_Condition', order=data['Medical_Condition'].value_counts().index, palette='viridis', hue='Medical_Condition', legend=False, ax=ax)
        ax.set_title('Count of Patients by Medical Condition')
        ax.set_xlabel('Medical Condition')
        ax.set_ylabel('Number of Patients')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

with tab2:
    with st.expander("Click to view: Proportion of Patients by Gender"):
        st.subheader("Proportion of Patients by Gender")
        fig, ax = plt.subplots(figsize=(8, 8))
        gender_counts = data['Gender'].value_counts()
        colors = ['#ff9999', '#66b3ff']
        ax.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=140, colors=colors)
        ax.set_title('Proportion of Patients by Gender')
        ax.axis('equal')
        st.pyplot(fig)

with tab3:
    with st.expander("Click to view: Distribution of Patient Ages"):
        st.subheader("Distribution of Patient Ages")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(data['Age'], bins=20, kde=True, color='#2ecc71', ax=ax)
        ax.set_title('Distribution of Patient Ages')
        ax.set_xlabel('Age')
        ax.set_ylabel('Frequency')
        st.pyplot(fig)

with tab4:
    with st.expander("Click to view: Billing Amount vs. Age (Colored by Gender)"):
        st.subheader("Billing Amount vs. Age (Colored by Gender)")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=data, x='Age', y='BillingAmount', hue='Gender', palette='Set2', ax=ax)
        ax.set_title('Billing Amount vs. Age (Colored by Gender)')
        ax.set_xlabel('Age')
        ax.set_ylabel('Billing Amount')
        st.pyplot(fig)

with tab5:
    with st.expander("Click to view: Distribution of Billing Amount by Medical Condition"):
        st.subheader("Distribution of Billing Amount by Medical Condition")
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.boxplot(data=data, x='Medical_Condition', y='BillingAmount', palette='tab10', hue='Medical_Condition', legend=False, ax=ax)
        ax.set_title('Distribution of Billing Amount by Medical Condition')
        ax.set_xlabel('Medical Condition')
        ax.set_ylabel('Billing Amount')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

st.markdown("---")
st.markdown("<p style='text-align: center; color: #555;'>Developed with ❤️ using Streamlit, Pandas, Scikit-learn, Matplotlib, and Seaborn</p>", unsafe_allow_html=True)
