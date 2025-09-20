import streamlit as st
import pandas as pd
import pickle

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

st.title("🚢 Titanic Survival Prediction")

# User input fields
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.slider("Number of Siblings/Spouses Aboard", 0, 8, 0)
parch = st.slider("Number of Parents/Children Aboard", 0, 6, 0)
fare = st.slider("Fare", 0, 500, 50)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

# Convert inputs to DataFrame
data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex_male": [1 if sex == "male" else 0],
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "Embarked_Q": [1 if embarked == "Q" else 0],
    "Embarked_S": [1 if embarked == "S" else 0]
})

# Make prediction
if st.button("Predict Survival"):
    prediction = model.predict(data)[0]
    if prediction == 1:
        st.success("🎉 This passenger is predicted to SURVIVE!")
    else:
        st.error("☠️ This passenger is predicted NOT to survive.")
