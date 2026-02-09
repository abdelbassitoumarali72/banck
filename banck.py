import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

with st.sidebar :
    st.subheader("🔍 À propos de l'application")
    st.write("Cette application prédire la probabilité qu'un client souscrive à un dépôt à terme en fonction de certaines caractéristiques financières et de communication.")
    st.write("- Nombre des Jours écoulés depuis le dernier contact d'une campagne précédente (-1 signifie jamais contacté)")

st.title('🏦 Prédiction de la souscription à un dépôt à terme')

df = pd.read_csv('bank_clean.csv')
x = df[['balance', 'duration',"campaign", 'previous', 'pdays']]
y = df['deposit']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

c1, c2,  = st.columns(2)

balance = st.number_input('Solde annuel moyen du compte:', min_value=0)
with c1:
    duration = st.number_input('Durée de la dernière communication en secondes:', min_value=0)    
    pdays = st.number_input('Nombre des Jours écoulés depuis le dernier contact d une campagne précédente', min_value=-1)
with c2:
    campaign = st.number_input('Nombre de contacts effectués durant cette campagne:', min_value=0)
    previous = st.number_input('Nombre de contacts effectués avant cette campagne:', min_value=0)

Col1, col2, col3 = st.columns(3)
with col2:
    if st.button("PRÉDIRE", key="predict_button", help="Cliquez pour prédire la probabilité de souscription à un dépôt à terme", use_container_width=True):
        input_data = np.array([[balance, duration, campaign, previous, pdays]])
        prediction = model.predict_proba(input_data)
if 'prediction' in locals():
    if (prediction[0][1] > 0.5).any():
        st.markdown(f"<span style='color: orange; font-size: 24px;'>Probabilité de souscription à un dépôt à terme: {prediction[0][1]:.2f}</span>",unsafe_allow_html=True)
        st.markdown(f"<span style='color: orange; font-size: 24px;'>Le client est susceptible de souscrire à un dépôt à terme.</span>",unsafe_allow_html=True)
    else:
        st.markdown(f"<span style='color: red; font-size: 24px;'>Probabilité de souscription à un dépôt à terme: {prediction[0][1]:.2f}</span>",unsafe_allow_html=True)
        st.markdown(f"<span style='color: red; font-size: 24px;'>Le client n'est pas susceptible de souscrire à un dépôt à terme.</span>",unsafe_allow_html=True)
        