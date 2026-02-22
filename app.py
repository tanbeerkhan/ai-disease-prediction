import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Disease Prediction", layout="wide")

# ---------------- SIDEBAR ----------------
st.sidebar.title("🏥 Navigation")
page = st.sidebar.radio("Go to", ["Prediction", "Patient History", "About"])

# ---------------- DATA ----------------
np.random.seed(42)

symptoms = [
"Fever","High Fever","Headache","Migraine","Fatigue","Body Ache",
"Chills","Sweating","Cough","Dry Cough","Sore Throat","Runny Nose",
"Shortness of Breath","Chest Pain","Nausea","Vomiting","Diarrhea",
"Constipation","Abdominal Pain","Loss of Appetite","Dizziness",
"Blurred Vision","Skin Rash","Joint Pain","Muscle Pain",
"Weight Loss","Frequent Urination","Burning Urination",
"Night Sweats","Yellow Eyes"
]

disease_profiles = {
"Flu": ["Fever","Cough","Body Ache","Fatigue"],
"COVID-19": ["Fever","Dry Cough","Shortness of Breath","Fatigue"],
"Heart Attack": ["Chest Pain","Shortness of Breath","Dizziness"],
"Diabetes": ["Frequent Urination","Weight Loss","Fatigue"],
"Dengue": ["High Fever","Joint Pain","Skin Rash"],
"Malaria": ["Fever","Chills","Sweating"]
}

data = []
for disease, sym_list in disease_profiles.items():
    for i in range(50):
        row = []
        for s in symptoms:
            if s in sym_list:
                row.append(1)
            else:
                row.append(np.random.choice([0,1], p=[0.85,0.15]))
        row.append(disease)
        data.append(row)

df = pd.DataFrame(data, columns=symptoms + ["Disease"])

X = df[symptoms]
y = df["Disease"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# ================= PREDICTION PAGE =================
if page == "Prediction":

    st.title("🧠 AI Disease Prediction System")
    st.markdown("### Professional Medical Decision Support")

    name = st.text_input("Patient Name")
    age = st.number_input("Age", 1, 120)
    gender = st.selectbox("Gender", ["Male","Female","Other"])

    st.subheader("Select Symptoms")

    cols = st.columns(4)
    user_input = []

    for i, symptom in enumerate(symptoms):
        with cols[i % 4]:
            value = st.checkbox(symptom)
            user_input.append(1 if value else 0)

    if st.button("🔍 Predict Disease"):

        input_array = np.array(user_input).reshape(1,-1)
        probabilities = model.predict_proba(input_array)[0]
        sorted_indices = np.argsort(probabilities)[::-1]

        top3 = sorted_indices[:3]
        diseases = encoder.inverse_transform(top3)
        probs = probabilities[top3]*100

        st.success(f"Primary Prediction: {diseases[0]}")
        st.info(f"Confidence: {probs[0]:.2f}%")
        st.write(f"Model Accuracy: {accuracy*100:.2f}%")

        # Save history
        record = {
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Predicted Disease": diseases[0],
            "Confidence": probs[0],
            "Date": datetime.datetime.now()
        }

        history_df = pd.DataFrame([record])

        try:
            existing = pd.read_csv("patient_history.csv")
            updated = pd.concat([existing, history_df], ignore_index=True)
            updated.to_csv("patient_history.csv", index=False)
        except:
            history_df.to_csv("patient_history.csv", index=False)

        # PDF GENERATION
        pdf_file = "Medical_Report.pdf"
        doc = SimpleDocTemplate(pdf_file, pagesize=A4)
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("<b>AI Medical Report</b>", styles["Title"]))
        elements.append(Spacer(1, 0.5*inch))
        elements.append(Paragraph(f"Patient: {name}", styles["Normal"]))
        elements.append(Paragraph(f"Age: {age}", styles["Normal"]))
        elements.append(Paragraph(f"Gender: {gender}", styles["Normal"]))
        elements.append(Paragraph(f"Diagnosis: {diseases[0]}", styles["Normal"]))
        elements.append(Paragraph(f"Confidence: {probs[0]:.2f}%", styles["Normal"]))
        elements.append(Paragraph(f"Date: {datetime.datetime.now()}", styles["Normal"]))

        doc.build(elements)

        with open(pdf_file, "rb") as file:
            st.download_button(
                label="📄 Download Medical Report",
                data=file,
                file_name="Medical_Report.pdf",
                mime="application/pdf"
            )

# ================= HISTORY PAGE =================
elif page == "Patient History":

    st.title("📊 Patient History")

    try:
        df_history = pd.read_csv("patient_history.csv")
        search = st.text_input("Search by Name")
        if search:
            df_history = df_history[df_history["Name"].str.contains(search, case=False)]
        st.dataframe(df_history)
    except:
        st.warning("No patient records found.")

# ================= ABOUT PAGE =================
else:
    st.title("ℹ️ About This System")
    st.write("""
    This AI-based system predicts diseases based on selected symptoms.
    Built using:
    - Streamlit
    - Random Forest Machine Learning
    - PDF Report Generation
    - Patient Data Logging
    """)