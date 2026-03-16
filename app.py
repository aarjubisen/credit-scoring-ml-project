import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_model


# Page Title
st.title("Credit Scoring Dashboard")

st.write("Machine Learning model to predict loan approval.")

# Load dataset
data = load_data("dataset/credit_data.csv")

# Show dataset
st.subheader("Dataset Preview")
st.dataframe(data)

# Graph Section
st.subheader("Data Visualization")

fig, ax = plt.subplots()
sns.countplot(x="loan_status", data=data, ax=ax)

st.pyplot(fig)


# Model training
X, y = preprocess_data(data)

model, X_test, y_test = train_model(X, y)

st.subheader("Loan Prediction")

income = st.number_input("Income")
debt = st.number_input("Debt")
credit_history = st.selectbox("Credit History", [0,1])


if st.button("Predict Loan Status"):

    prediction = model.predict([[income, debt, credit_history]])

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")