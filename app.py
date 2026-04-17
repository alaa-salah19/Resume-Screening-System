import streamlit as st
import PyPDF2
import pickle
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

import base64

def set_background(image_file):
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()
    page_bg_img = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-attachment: fixed;
        background-position: center;
        font-family: 'Segoe UI', sans-serif;
    }}

    .stButton button {{
        background-color: #ffffff33;
        color: #fff;
        border: none;
        padding: 0.5em 1em;
        border-radius: 12px;
        backdrop-filter: blur(5px);
        font-weight: bold;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }}

    .stButton button:hover {{
        background-color: #ffffff55;
        transform: scale(1.05);
        color: #000;
    }}

    .stTextArea textarea {{
        background-color: #ffffff22;
        color: #ffffff;
        border: none;
        border-radius: 10px;
        backdrop-filter: blur(5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }}

    .stFileUploader {{
        background-color: #ffffff22;
        border-radius: 12px;
        backdrop-filter: blur(5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }}

    .stFileUploader:hover {{
        background-color: #ffffff33;
    }}

    .css-1aumxhk, .css-1cpxqw2 {{
        color: #ffffff !important;
        text-shadow: 1px 1px 3px #000;
    
    }}
    </style>
    """
    st.markdown(page_bg_img, unsafe_allow_html=True)



# Ensure NLTK resources are downloaded
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

# Load saved model, vectorizer, and label encoder
@st.cache_resource
def load_resources():
    model = pickle.load(open("lgbm_model.pkl", "rb"))
    vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
    le = pickle.load(open("label_encoder.pkl", "rb"))
    return model, vectorizer, le

# Function to extract text from PDF
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

# Text preprocessing function (same as in training)
def preprocess_text(text):
    # remove links
    text = re.sub('http\S+\s', ' ', text)
    # remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', ' ', text)
    # remove repeated - or * characters
    text = re.sub(r'[-*]{2,}', ' ', text)
    # 
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    # remove # hashtags and @ mentions
    text = re.sub('#\S+\s', ' ', text)
    text = re.sub('@\S+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub('\s+', ' ', text).strip()
    text = text.lower()
    
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]
    
    return ' '.join(words)

# Main Streamlit App
def main():
    st.set_page_config(page_title="Resume Screening App", layout="centered")
    st.title("Resume Screening System")
    st.markdown("Upload your resume in PDF format.")
    set_background(r"res_png.png")  


    # Upload resume
    uploaded_file = st.file_uploader("Choose your resume (PDF)", type="pdf")

    if uploaded_file is not None:
        with st.spinner("Extracting and analyzing resume content..."):
            raw_text = extract_text_from_pdf(uploaded_file)
            clean_text = preprocess_text(raw_text)

            # Load model and vectorizer
            model, vectorizer, le = load_resources()

            # Vectorize input text
            vectorized_text = vectorizer.transform([clean_text])

            # Make prediction
            prediction = model.predict(vectorized_text)
            predicted_category = le.inverse_transform(prediction)[0]

            st.success(f"✅ Predicted Job Category: **{predicted_category}**")
            
            # # Optional: Show confidence score (if model supports predict_proba)
            # try:
            #     proba = model.predict_proba(vectorized_text)
            #     confidence = max(proba[0]) * 100
            #     st.info(f"🧠 Confidence Score: **{confidence:.2f}%**")
            # except:
            #     pass

            st.markdown("---")
            st.markdown("### Raw Extracted Text:")
            st.text_area("", value=raw_text, height=300, disabled=True)

# Run the app
if __name__ == "__main__":
    main()