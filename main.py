import streamlit as st
from dotenv import load_dotenv
import os

from pdf_utils import load_pdf
from vectorstore_utils import create_vectorstore
from qa_chain_utils import build_qa_chain

from langchain.text_splitter import CharacterTextSplitter

# Load API key
load_dotenv()

st.title("📄 PDF Chatbot")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:

    # Extract text
    text = load_pdf(uploaded_file)

    # Split text
    splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    text_chunks = splitter.split_text(text)

    # Create vectorstore
    vectorstore = create_vectorstore(text_chunks)

    # Build QA chain
    qa_chain = build_qa_chain(vectorstore)

    # Initialize conversation in session_state
    if "conversation" not in st.session_state:
        st.session_state.conversation = []

    # Function to handle sending question
    def submit_question():
        user_question = st.session_state.user_question
        if user_question:
            st.session_state.conversation.append(
                {"role": "user", "text": user_question})
            response = qa_chain.run(user_question)
            st.session_state.conversation.append(
                {"role": "bot", "text": response})
            st.session_state.user_question = ""  # Clear input

    # Input box with callback
    st.text_input("Ask a question:", key="user_question",
                  on_change=submit_question)

    # Display conversation
    for chat in st.session_state.conversation:
        if chat["role"] == "user":
            st.markdown(f"**You:** {chat['text']}")
        else:
            st.markdown(f"**Bot:** {chat['text']}")
