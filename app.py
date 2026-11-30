import joblib
import pandas as pd
import streamlit as st
import fitur

st.set_page_config(page_title="Prediksi Spesies Penguin", page_icon="🐧")
st.title("🐧 Klasifikasi Spesies Penguin Antarktika")
st.write("Masukkan ciri fisik dan lokasi pengamatan untuk memprediksi spesies penguin.")

@st.cache_resource
def load_model():
    return joblib.load('models/model_penguin.joblib')

model = load_model()

col1, col2 = st.columns(2)
with col1:
    island = st.selectbox("Pulau (island)", ["Torgersen", "Biscoe", "Dream"])
    sex = st.selectbox("Jenis Kelamin (sex)", ["male", "female"])
    bill_length = st.number_input("Panjang Paruh (mm)", 30.0, 65.0, 44.5)

with col2:
    bill_depth = st.number_input("Kedalaman Paruh (mm)", 12.0, 25.0, 17.2)
    flipper_length = st.number_input("Panjang Sirip (mm)", 170.0, 240.0, 201.0)
    body_mass = st.number_input("Massa Tubuh (gram)", 2500.0, 6500.0, 4200.0)

bill_ratio = bill_length / bill_depth
st.caption(f"Rasio Paruh Otomatis (`bill_ratio`): **{bill_ratio:.2f}**")

if st.button("Prediksi Spesies", type="primary"):
    input_df = pd.DataFrame([{
        'island': island,
        'bill_length_mm': bill_length,
        'bill_depth_mm': bill_depth,
        'flipper_length_mm': flipper_length,
        'body_mass_g': body_mass,
        'sex': sex
    }])
    
    prediksi = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    
    st.success(f"Hasil Prediksi Spesies: **{prediksi}**")
    
    df_proba = pd.DataFrame({
        'Spesies': model.classes_,
        'Probabilitas (%)': (proba * 100).round(2)
    })
    st.bar_chart(df_proba.set_index('Spesies'))