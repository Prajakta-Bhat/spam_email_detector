import streamlit as st
import pickle


st.set_page_config(page_title="Spam Detection", layout="centered")


st.markdown("""
<style>
div.stButton > button {
    background-color: #e63946;
    color: white;
    font-weight: bold;
    border-radius: 6px;
    padding: 8px 20px;
}
textarea {
    background-color: #000000 !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

try:
    model = pickle.load(open("spam_model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
except Exception as e:
    st.error("Model files not loaded")
    st.stop()


st.markdown("## Email / SMS Spam Detection")


st.markdown("**Enter the message**")


message = st.text_area(
    "",
    height=150,
    placeholder="Type your email or SMS here..."
)



if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message")
    else:
        with st.spinner("Analyzing message..."):
            message_vector = vectorizer.transform([message])
            prediction = model.predict(message_vector)

        if prediction[0] == 1:
            st.markdown("### 🚨 The Email is SPAM")
        else:
            st.markdown("### ✅ The Email is NOT SPAM")



