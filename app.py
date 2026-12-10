import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="CDSS - Prototip Diabetis", layout="centered")
st.title("Prototip CDSS: Classificació de Risc de Diabetis")
st.caption(
    "Eina de suport a la decisió clínica (CDSS). Ús exclusiu per a prototipatge i"
    " investigació."
)


@st.cache_resource
def cargar_modelo():
  return joblib.load("modelo_diabetes.pkl")


modelo = cargar_modelo()

st.subheader("Paràmetres del pacient")
col1, col2 = st.columns(2)

with col1:
  glucosa = st.number_input(
      "Glucosa en dejú (mg/dL)", min_value=40, max_value=400, value=110
  )
  imc = st.number_input(
      "Índex de Massa Corporal (IMC)",
      min_value=10.0,
      max_value=70.0,
      value=25.0,
      step=0.1,
  )

with col2:
  pressio = st.number_input(
      "Pressió arterial diastòlica (mm Hg)", min_value=30, max_value=150, value=70
  )
  edat = st.number_input("Edat (anys)", min_value=1, max_value=120, value=35)

if st.button("Avaluar pacient", type="primary"):
  entrada = np.array([[glucosa, pressio, imc, edat]])
  classe_predita = modelo.predict(entrada)[0]
  probabilitats = modelo.predict_proba(entrada)[0]

  st.divider()
  if classe_predita == 1:
    st.error(
        f"**Classe predita: Positiu / Risc alt** (Probabilitat:"
        f" {probabilitats[1]*100:.1f}%)"
    )
  else:
    st.success(
        f"**Classe predita: Negatiu / Risc baix** (Probabilitat:"
        f" {probabilitats[0]*100:.1f}%)"
    )