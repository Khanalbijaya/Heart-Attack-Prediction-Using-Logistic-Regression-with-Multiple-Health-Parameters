import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from model import LogisticRegression
import sklearn.model_selection as sk
from sklearn.metrics import accuracy_score, confusion_matrix
import streamlit as st
from sklearn.preprocessing import StandardScaler

st.title("Logistic Regression")
data = pd.read_csv("data.csv") #reads csv file containing dataset into pandas

x = data[["Weight","Exercise","Cholesterol","Diabetes"]].values
y = data["HeartAttack"].values
scaler = StandardScaler()
x_scale = scaler.fit_transform(x)

col1, col2 = st.columns(2)

with col1:
    st.header("DataSet preivew")
    st.dataframe(data.head())

with col2:
    st.subheader("DataSet visulization")
    fig ,ax =plt.subplots()
    scatter = ax.scatter(x[:,0],x[:,1],c=y, cmap = "viridis")
    ax.set_xlabel("Weight")
    ax.set_ylabel("Exercise")
    legend1 = ax.legend(*scatter.legend_elements(), title="HeartAttack")
    st.pyplot(fig)


st.sidebar.header("Model Training")
learn_rate = st.sidebar.slider("Learning Rate", 0.001, 0.1, 0.01)
iters = st.sidebar.slider("Iterations", 1000, 5000, 2000)


if st.button("Train Model"):
    x_train, x_test, y_train, y_test = sk.train_test_split(x_scale, y, test_size=0.2, random_state=42)
    model = LogisticRegression(learn_rate, iters)
    model.fit(x_train, y_train)
    y_pred = model.probability(x_test)

    accuracy = accuracy_score(y_test,y_pred)
    cm = confusion_matrix(y_test,y_pred)

    st.session_state["model"] = model
    st.session_state["accuracy"] = accuracy
    st.session_state["cm"] = cm
    st.session_state["loss"] = model.loss_history
    st.session_state["trained"] = True

if "trained" in st.session_state:
        st.subheader("Model Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{st.session_state['accuracy']:.2f}")

        with col2:
            st.text("Confusion Matrix")
            st.write(st.session_state["cm"])

        st.subheader("Loss Curve")
        fig, ax = plt.subplots()
        ax.plot(st.session_state["loss"], label="Loss")
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Loss")
        ax.set_title("Loss Curve")
        ax.legend()
        st.pyplot(fig)

st.header("Make a Prediction")
weight_input = st.number_input("Weight", min_value=0.0, max_value=300.0, value=70.0)
exercise_input = st.number_input("Exercise (hours per week)", min_value=0.0, max_value=20.0, value=3.0)
cholesterol_input = st.number_input("Cholesterol", min_value=0.0, max_value=300.0, value=200.0)
diabetes_input = st.selectbox("Diabetes", options=[0, 1], index=0)



if st.button("Predict"):
    if "model" not in st.session_state:
        st.error("Please train the model first!")
    else:
        model =st.session_state["model"]
        value = np.array([[weight_input, exercise_input, cholesterol_input, diabetes_input]])
        value = scaler.transform(value)
        pred = model.probability(value)[0]

        if pred == 1:
            st.success("congratulation!!! you got a heart attack.")      
        else:
            st.error("you are not eligible for heart attack.")
         
