import streamlit as st
import joblib

# Load the saved model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.title("🤖 Sentiment Analyser")
st.write("Enter a review to see if it's Positive or Negative.")

user_input = st.text_input("Your Review:")

if st.button("Analyze"):
    # Translate input text to numbers
    transformed_input = vectorizer.transform([user_input])
    # Predict
    prediction = model.predict(transformed_input)
    
    if prediction[0] == 1:
        st.success("This is a POSITIVE review! 😊")
    else:
        st.error("This is a NEGATIVE review! 😠")