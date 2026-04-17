# 📄 Resume Screening System

An end-to-end Automated Resume Classification system built with **NLP** and **Streamlit**. This project classifies resumes into 24 different professional domains with high precision, streamline the recruitment process.

![App Interface](app_screenshot.png)

## 🎯 Project Overview
This system uses Natural Language Processing to extract and analyze text from resumes, then applies a machine learning model to categorize them. This significantly reduces the manual effort required by HR departments to filter candidates.

## 🚀 Key Features
* **Automated Classification:** Supports 24 professional categories (e.g., DESIGNER, INFORMATION-TECHNOLOGY, BUSINESS-DEVELOPMENT, etc.).
* **Advanced NLP Pipeline:** Utilizes `TfidfVectorizer` for feature extraction and sophisticated text preprocessing.
* **High Performance:** Powered by **LightGBM**.
* **Robust Design:** Handles imbalanced datasets using strategic class weighting.

## 🛠️ Technical Stack
* **Language:** Python 3.9
* **Frontend:** [Streamlit](https://streamlit.io/)
* **ML Library:** LightGBM, Scikit-learn
* **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency)
* **Serialization:** Pickle (`.pkl`) for saving models and transformers.

## 📁 Repository Structure
* `app.py`: The main Streamlit application script.
* `project_NLP.ipynb`: The Jupyter Notebook containing the data analysis and model training.
* `lgbm_model.pkl`: The trained LightGBM model.
* `tfidf_vectorizer.pkl`: The saved TF-IDF vectorizer for text transformation.
* `label_encoder.pkl`: The saved label encoder for decoding predictions.
* `app_screenshot.png`: Visual preview of the application.
