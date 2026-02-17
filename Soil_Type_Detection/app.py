import streamlit as st
import pytesseract
import cv2
from PIL import Image
import re
import numpy as np
import joblib
from fpdf import FPDF

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


import base64

def set_bg(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
    st.markdown("""
<style>
.main .block-container {
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    max-width: 100% !important;
}
</style>
""", unsafe_allow_html=True)
    st.markdown("""
<style>
[data-testid="stSidebar"] { display: none; }
[data-testid="collapsedControl"] { display: none; }
</style>
""", unsafe_allow_html=True)


def clean_text(text):
    return str(text).encode("latin-1", "ignore").decode("latin-1")

# ===============================
# Helper function (PDF safe)
# ===============================
def extract_soil_values(text):
    def find(pattern):
        match = re.search(pattern, text, re.IGNORECASE)
        return float(match.group(1)) if match else 0.0

    N = find(r"nitrogen.*?(\d+\.?\d*)")
    P = find(r"phosphorus.*?(\d+\.?\d*)")
    K = find(r"potassium[^0-9]*([\d\.]+)")
    ph = find(r"\bph\b.*?(\d+\.?\d*)")

    return N, P, K, ph

# ===============================
# Load model & encoder
# ===============================
model = joblib.load("model/soil_model.pkl")
encoder = joblib.load("model/label_encoder.pkl")

def rule_based_soil(FN, FP, FK, Fph):
    if FN <= 40 and Fph <= 6.5:
        return "Sandy"
    elif FN <= 60 and Fph <= 7.2:
        return "Clay"
    elif FN <= 75:
        return "Red"
    elif FN <= 95:
        return "Loamy"
    else:
        return "Black"


# ===============================
# Crop details
# ===============================
crop_details = {
    "Groundnut": ("100-120 days", "Kharif"),
    "Carrot": ("70-80 days", "Rabi"),
    "Potato": ("90-110 days", "Rabi"),
    "Rice": ("120-150 days", "Kharif"),
    "Wheat": ("110-130 days", "Rabi"),
    "Tomato": ("90-100 days", "All seasons"),
    "Cotton": ("150-180 days", "Kharif"),
    "Maize": ("90-110 days", "Kharif"),
    "Pulses": ("80-100 days", "Rabi")
}

# ===============================
# UI
# ===============================
import streamlit as st
st.set_page_config(page_title="AI Soil System", layout="wide")
st.title("🌱 AI-Based Soil Analysis & Recommendation System")
set_bg("bg.jpg")

# Default values
N_img_val = 0.0
P_img_val = 0.0
K_img_val = 0.0
ph_img_val = 0.0

# ===============================
# Image Upload
# ===============================
uploaded_image = st.file_uploader("Upload Soil Lab Report", type=["jpg","png","jpeg"])

if uploaded_image:
    st.session_state["image_used"] = True
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Lab Report", width=600)

    extracted_text = pytesseract.image_to_string(image)
    N_img_val, P_img_val, K_img_val, ph_img_val = extract_soil_values(extracted_text)


# ===============================
# Image Values
# ===============================
st.subheader("🧪 Soil Parameters (From image)")

N_img = st.number_input("Nitrogen (N)", min_value=0.0, value=N_img_val)
P_img = st.number_input("Phosphorus (P)", min_value=0.0, value=P_img_val)
K_img = st.number_input("Potassium (K)", min_value=0.0, value=K_img_val)
ph_img = st.number_input("ph", min_value=0.0, value=ph_img_val)

# ===============================
# Manual Values
# ===============================
st.subheader("🧪 Enter Soil Parameters (Manual)")

col1, col2 = st.columns(2)
with col1:
    N = st.number_input("Nitrogen (N)", min_value=0.0, key="N_manual")
    P = st.number_input("Phosphorus (P)", min_value=0.0, key="P_manual") 
with col2:
    K = st.number_input("Potassium (K)", min_value=0.0, key="K_manual")
    ph = st.number_input("ph", min_value=0.0, max_value=14.0, key="ph_manual")

# ===============================
# Button
# ===============================
if st.button("🔍 Analyze Soil"):

    if st.session_state.get("image_used", False):
        input_data = np.array([[N_img, P_img, K_img, ph_img]])
        source = "Image (Lab Report)"
    else:
        input_data = np.array([[N, P, K, ph]])
        source = "Manual Entry"

    if source == "Image (Lab Report)":
        FN, FP, FK, Fph = N_img, P_img, K_img, ph_img
    else:
        FN, FP, FK, Fph = N, P, K, ph

    soil = rule_based_soil(FN, FP, FK, Fph)

    # NOW FN exists
    deficiencies = []
    if FN < 50:
        deficiencies.append("Nitrogen")
    if FP < 30:
        deficiencies.append("Phosphorus")
    if FK < 40:
        deficiencies.append("Potassium")

    st.success(f"🌾 Predicted Soil Type: **{soil}**")
    st.info(f"📌 Data Source: {source}")
   
    
    # ===============================
    # Crop Recommendation
    # ===============================
    soil_crop_map = {
        "Sandy": ["Groundnut", "Carrot", "Potato"],
        "Clay": ["Rice", "Wheat", "Pulses"],
        "Loamy": ["Tomato", "Maize", "Pulses"],
        "Black": ["Cotton", "Maize", "Pulses"],
        "Red": ["Groundnut", "Pulses", "Carrot"]
    }

    crops = soil_crop_map.get(soil, [])

    st.subheader("🌱 Recommended Crops")
    for crop in crops:
        if crop in crop_details:
            ht, season = crop_details[crop]
            st.markdown(
                f"""
                <div style="background:#e8f5e9;padding:10px;border-radius:10px;margin-bottom:8px;color:brown">
                <b>{crop}</b><br>
                🌾 Harvest Time: {ht}<br>
                🌦️ Best Season: {season}
                </div>
                """,
                unsafe_allow_html=True
            )

    # ===============================
    # Chemical Fertilizer
    # ===============================
    st.subheader("🧪 Chemical Fertilizer Recommendation")

    fert_map = {
        "Sandy": "Urea, DAP",
        "Clay": "Urea, MOP",
        "Loamy": "NPK (10-26-26)",
        "Black": "DAP, MOP",
        "Red": "Urea, SSP"
    }

    fertilizer = fert_map.get(soil, "N/A")
    st.warning(fertilizer)

    # ===============================
    # Eco-Friendly Fertilizer
    # ===============================
    st.subheader("🌿 Eco-Friendly Fertilizer Recommendation")

    eco_fert_map = {
        "Sandy": "Vermicompost, Green manure, Neem cake",
        "Clay": "Farmyard manure (FYM), Compost, Biofertilizers",
        "Loamy": "Vermicompost, Panchagavya, Biofertilizers",
        "Black": "Compost, Green manure, Neem cake",
        "Red": "FYM, Vermicompost, Phosphate solubilizing bacteria"
    }

    eco_fertilizer = eco_fert_map.get(soil, "N/A")
    st.success(eco_fertilizer)

    # ===============================
    # Water Requirement
    # ===============================
    st.subheader("💧 Water Requirement per Acre")

    water_map = {
        "Sandy": "6000-8000 litres (frequent irrigation)",
        "Clay": "3000-4000 litres (slow absorption)",
        "Loamy": "4000-5000 litres (ideal balance)",
        "Black": "3500-4500 litres",
        "Red": "4500-5500 litres"
    }

    water = water_map.get(soil, "N/A")
    st.info(water)

    # ===============================
    # Nutrient Deficiency
    # ===============================
    st.subheader("⚠️ Nutrient Deficiency Status")

    deficiencies = []
    if FN < 50:
        deficiencies.append("Nitrogen")
    if FP < 30:
        deficiencies.append("Phosphorus")
    if FK < 40:
        deficiencies.append("Potassium")


    if deficiencies:
        st.error(", ".join(deficiencies))
    else:
        st.success("No major nutrient deficiencies detected")

    # ===============================
    # PDF REPORT
    # ===============================
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 12, "AI-Based Soil Analysis Report", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Soil Analysis Details", ln=True)
    pdf.set_font("Arial", size=11)

    pdf.cell(0, 8, f"Soil Type: {soil}", ln=True)
    pdf.cell(0, 8, clean_text(f"Nitrogen (N): {FN}"), ln=True)
    pdf.cell(0, 8, clean_text(f"Phosphorus (P): {FP}"), ln=True)
    pdf.cell(0, 8, clean_text(f"Potassium (K): {FK}"), ln=True)
    pdf.cell(0, 8, clean_text(f"ph Value: {Fph}"), ln=True)

    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Recommended Crops", ln=True)
    pdf.set_font("Arial", size=11)

    for i, c in enumerate(crops, start=1):
        ht, season = crop_details[c]
        pdf.cell(0, 8, clean_text(f"{i}. {c} - {ht} - {season}"), ln=True)

    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Chemical Fertilizer Recommendation", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, clean_text(fertilizer))
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Eco-Friendly Fertilizer Recommendation", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, clean_text(eco_fertilizer))
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Water Requirement (per acre)", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, clean_text(water))
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, "Nutrient Deficiency Status", ln=True)
    pdf.set_font("Arial", size=11)

    if deficiencies:
        pdf.cell(0, 8, clean_text(", ".join(deficiencies)), ln=True)
    else:
        pdf.cell(0, 8, "No major nutrient deficiencies detected", ln=True)

    pdf.ln(10)
    pdf.set_font("Arial", "I", 9)
    pdf.cell(0, 10, "Generated by AI-Based Soil Recommendation System", align="C")

    pdf.output("soil_report.pdf")

    with open("soil_report.pdf", "rb") as f:
        st.download_button("📄 Download PDF Report", f, file_name="soil_report.pdf")