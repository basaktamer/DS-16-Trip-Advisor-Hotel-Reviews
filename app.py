import streamlit as st
import tensorflow as tf
import pickle
import pandas as pd
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="Basak's Hotel Sentiment Analyzer", page_icon="🏨")

# Header Image
try:
    header_img = Image.open('hotel_shaped_cloud.png')
    st.image(header_img, use_container_width=True)
except Exception:
    st.title("🏨 Hotel Sentiment Analyzer")

# 2. Load Assets (Cached for Speed)
@st.cache_resource
def load_all_assets():
    # Load the model
    model = tf.keras.models.load_model('hotel_sentiment_model.keras')
    
    # Load the vectorizer
    with open('vectorizer.pkl', 'rb') as f:
        vect = pickle.load(f)
    return model, vect

model, vect = load_all_assets()

# 3. User Interface
st.markdown("### How does the guest feel?")
user_input = st.text_area("Paste a review here:", placeholder="The staff was amazing...")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        # Transform input
        # Note: Ensure the input is a list/array
        transformed = vect.transform([user_input]).toarray()
        
        # Predict
        prediction = model.predict(transformed)
        score = float(prediction[0][0]) # Convert to standard float
        
        if score > 0.5:
            st.success(f"### 🌟 5-Star Experience (Confidence: {score:.2%})")
            st.balloons()
        else:
            st.error(f"### 🛑 1-Star Experience (Confidence: {(1-score):.2%})")
    else:
        st.warning("Please enter text before analyzing.")