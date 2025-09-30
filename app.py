# app.py - Streamlit App for Spotify Song Mood Predictor (Without API)

import streamlit as st
import pandas as pd
import joblib

# ---------------- Load Model and Preprocessing ----------------
try:
    model = joblib.load('E:\\Important files\\Song Mood Predictor\\songs_models.pkl')
    scalers = joblib.load('E:\\Important files\\Song Mood Predictor\\scalars.pkl')
    le = joblib.load('E:\\Important files\\Song Mood Predictor\\label_encoder.pkl')
except FileNotFoundError as e:
    st.error(f"Error: Missing file {e}. Place your model and encoders in correct folder.")
    st.stop()

feature_names = [
    'duration_ms', 'track_popularity', 'danceability', 'energy', 'key',
    'loudness', 'mode', 'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="🎵 Song Mood Predictor", page_icon="🎶", layout="centered")

st.title("🎵 Song Mood Predictor")
st.write("Enter song features manually and predict mood.")

# Sidebar for aesthetics
st.sidebar.header("⚙️ Settings")
st.sidebar.info("This version works without Spotify API. Enter values manually.")

# Input sliders for features
duration_ms = st.number_input("Duration (ms)", min_value=60000, max_value=600000, step=1000, value=180000)
track_popularity = st.slider("Popularity", 0, 100, 50)
danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
energy = st.slider("Energy", 0.0, 1.0, 0.5)
key = st.slider("Key", 0, 11, 5)
loudness = st.slider("Loudness (dB)", -60.0, 0.0, -10.0)
mode = st.radio("Mode", [0, 1], index=1)
speechiness = st.slider("Speechiness", 0.0, 1.0, 0.1)
acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
liveness = st.slider("Liveness", 0.0, 1.0, 0.2)
valence = st.slider("Valence", 0.0, 1.0, 0.5)
tempo = st.slider("Tempo (BPM)", 40.0, 220.0, 120.0)

if st.button("🎯 Predict Mood"):
    try:
        input_data = {
            "duration_ms": duration_ms,
            "track_popularity": track_popularity,
            "danceability": danceability,
            "energy": energy,
            "key": key,
            "loudness": loudness,
            "mode": mode,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
        }

        input_df = pd.DataFrame([input_data])

        # Apply scalers
        for col in feature_names:
            if col in scalers:
                input_df[col] = scalers[col].transform(input_df[[col]])

        # Predict
        input_df = input_df[feature_names]
        prediction = model.predict(input_df)
        predicted_mood = le.inverse_transform(prediction)[0]

        st.success(f"🎶 Predicted Mood: **{predicted_mood}**")

    except Exception as e:
        st.error(f"Error: {e}")
