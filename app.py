import pandas as pd 
import pickle as pk
from sklearn.feature_extraction.text import TfidfVectorizer
import streamlit as st

model = pk.load(open('model.pkl','rb'))
scaler = pk.load(open('scaler.pkl','rb'))

# Page config
st.set_page_config(page_title="🎬 Movie Review Sentiment Analyzer", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    /* Set background of main container */
    .stApp {
        background-color: #e6e6e6; /* light grey */
    }

    /* Style text input */
    .stTextArea textarea {
        border-radius: 10px;
        padding: 12px;
        border: 1px solid #ccc;
        background-color: #ffffff; /* white input box */
    }

    /* Style button */
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        padding: 10px 20px;
        border-radius: 10px;
        border: none;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #ff1a1a;
        transform: scale(1.05);
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title(" Movie Review Sentiment Analyzer")
st.write("Enter a movie review below and find out whether it’s **Positive** or **Negative** ")

# Input
review = st.text_input('Enter Movie Review')

if st.button('Predict'):
    review_scale = scaler.transform([review]).toarray()
    result = model.predict(review_scale)
    if result[0] == 0:
        st.write('Negative Review')
    else:
        st.write('Positive Review')