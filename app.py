import streamlit as st
from dotenv import load_dotenv
import os
import google.generativeai as genai

# Load the environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Choose a stable model
MODEL_NAME = "models/gemini-2.5-flash"  # You can also try: models/gemini-2.5-pro

# Page setup
st.set_page_config(page_title="Gemini RAG Chatbot", page_icon="🤖", layout="wide")

# Streamlit UI
st.title("💬 Gemini RAG Chatbot")
st.write("Ask any question below — powered by Google's Gemini API.")

# Input box for user query
user_input = st.text_input("Enter your question:", placeholder="Type something...")

if st.button("Ask"):
    if user_input.strip() == "":
        st.warning("Please enter a question.")
    else:
        try:
            # Generate content using Gemini API
            model = genai.GenerativeModel(MODEL_NAME)
            response = model.generate_content(user_input)

            st.success("✅ Response:")
            st.write(response.text)

            # --- 🔽 Add Download Option ---
            if response.text:
                st.download_button(
                    label="📥 Download Response",
                    data=response.text,
                    file_name="gemini_response.txt",
                    mime="text/plain"
                )

        except Exception as e:
            st.error(f"❌ Error: {e}")

st.caption("Built with ❤️ using Streamlit and Gemini API.")
