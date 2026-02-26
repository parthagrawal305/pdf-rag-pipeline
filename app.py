import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import os
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# --- Rate limiter for Groq free tier (30 RPM) ---
_last_call_time = 0


def rate_limited_delay():
    global _last_call_time
    elapsed = time.time() - _last_call_time
    if elapsed < 2.5:
        time.sleep(2.5 - elapsed)
    _last_call_time = time.time()


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)


def query_documents(question, pdf_docs):
    text = get_pdf_text(pdf_docs)
    chunks = get_text_chunks(text)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_texts(chunks, embedding=embeddings)

    docs = db.similarity_search(question, k=4)
    context = "\n\n".join([doc.page_content for doc in docs])

    rate_limited_delay()

    prompt = ChatPromptTemplate.from_template(
        """Answer the question as detailed as possible from the provided context.
If the answer is not in the context, say "I couldn't find this in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""
    )

    model = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    chain = prompt | model
    result = chain.invoke({"context": context, "question": question})
    return result.content


def main():
    st.set_page_config(page_title="PDF RAG Pipeline", page_icon="📄", layout="wide")

    # --- Custom CSS ---
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

            html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

            .main > div { max-width: 900px; margin: 0 auto; }

            .stChatMessage { border-radius: 12px; }

            [data-testid="stSidebar"] {
                background-color: #131620;
                border-right: 1px solid #1E2230;
            }

            [data-testid="stSidebar"] .stMarkdown h1 {
                font-size: 1.1rem;
                font-weight: 600;
                letter-spacing: -0.01em;
                color: #E0E0E0;
            }

            .status-badge {
                display: inline-block;
                padding: 3px 10px;
                border-radius: 20px;
                font-size: 0.75rem;
                font-weight: 500;
                margin-bottom: 8px;
            }
            .badge-ok { background: #1a3a2a; color: #4ADE80; }
            .badge-warn { background: #3a2a1a; color: #FBBF24; }

            div[data-testid="stFileUploader"] > div:first-child {
                border: 1px dashed #2E3445;
                border-radius: 10px;
                background: #141824;
            }

            .header-area {
                padding: 2rem 0 1rem 0;
                border-bottom: 1px solid #1E2230;
                margin-bottom: 1.5rem;
            }
            .header-area h1 {
                font-size: 1.6rem;
                font-weight: 600;
                margin: 0;
                letter-spacing: -0.02em;
            }
            .header-area p {
                color: #8B93A7;
                font-size: 0.9rem;
                margin-top: 4px;
            }

            footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # --- Header ---
    st.markdown(
        """
        <div class="header-area">
            <h1>📄 PDF RAG Pipeline</h1>
            <p>Upload documents, ask questions, get answers grounded in your data</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("# Settings")

        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            groq_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
            if groq_key:
                os.environ["GROQ_API_KEY"] = groq_key

        if groq_key:
            st.markdown('<span class="status-badge badge-ok">● Groq connected</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-badge badge-warn">● Key missing</span>', unsafe_allow_html=True)
            return

        st.markdown(
            """<div style="font-size: 0.78rem; color: #6B7280; margin-bottom: 16px;">
            Model: <code>llama-3.3-70b</code> · Rate: 30 RPM
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("# Documents")

        pdf_docs = st.file_uploader(
            "Upload PDFs",
            accept_multiple_files=True,
            type=["pdf"],
            label_visibility="collapsed",
        )

        if pdf_docs:
            st.markdown(
                f'<div style="font-size: 0.8rem; color: #9CA3AF;">{len(pdf_docs)} file{"s" if len(pdf_docs) > 1 else ""} selected</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        col1, col2 = st.columns(2)
        if col1.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if st.session_state.messages:
            df = pd.DataFrame(
                [
                    {"Question": m["content"], "Role": m["role"], "Time": datetime.now().isoformat()}
                    for m in st.session_state.messages
                ]
            )
            csv = df.to_csv(index=False)
            col2.download_button("Export", csv, "chat.csv", "text/csv", use_container_width=True)

    # --- Chat ---
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about your documents..."):
        if not pdf_docs:
            st.warning("Upload a PDF first.")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    answer = query_documents(prompt, pdf_docs)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()