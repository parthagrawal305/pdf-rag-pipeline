import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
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
    """Enforce minimum 2.5s between LLM calls to stay under 30 RPM."""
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
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000
    )
    return text_splitter.split_text(text)


def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store


def query_documents(question, pdf_docs):
    """Full RAG pipeline: extract → chunk → embed → search → answer."""
    # Build/load FAISS index
    text = get_pdf_text(pdf_docs)
    chunks = get_text_chunks(text)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_texts(chunks, embedding=embeddings)

    # Similarity search
    docs = db.similarity_search(question, k=4)
    context = "\n\n".join([doc.page_content for doc in docs])

    # LLM query with rate limiting
    rate_limited_delay()

    prompt = ChatPromptTemplate.from_template(
        """Answer the question as detailed as possible from the provided context.
If the answer is not in the context, say so clearly.

For financial documents, pay attention to:
- Financial statements and ratios
- Related party transactions
- Key management personnel remuneration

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
    st.set_page_config(page_title="PDF RAG Pipeline", page_icon="📚")

    # Chat UI styling
    st.markdown(
        """
        <style>
            .chat-message {padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex;}
            .chat-message.user {background-color: #2b313e;}
            .chat-message.bot {background-color: #475063;}
            .chat-message .message {padding: 0 1.5rem; color: #fff; width: 100%;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.header("PDF RAG Pipeline 📚")
    st.caption("Upload PDFs → ask questions → get answers backed by your documents")

    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    with st.sidebar:
        st.title("Settings")

        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            groq_key = st.text_input("Groq API Key:", type="password")
            if groq_key:
                os.environ["GROQ_API_KEY"] = groq_key
            else:
                st.warning("Set GROQ_API_KEY in .env or enter it here.")
                return

        st.success("✓ Groq API key loaded")
        st.info("Model: Llama 3.3 70B · Rate limited: 30 RPM")

        st.markdown("---")
        st.title("Documents")

        col1, col2 = st.columns(2)
        if col2.button("Reset"):
            st.session_state.conversation_history = []
            st.rerun()
        if col1.button("Undo Last"):
            if st.session_state.conversation_history:
                st.session_state.conversation_history.pop()
                st.rerun()

        pdf_docs = st.file_uploader(
            "Upload PDF files",
            accept_multiple_files=True,
            type=["pdf"],
        )
        if st.button("Process PDFs"):
            if pdf_docs:
                with st.spinner("Chunking and indexing..."):
                    try:
                        test_text = get_pdf_text(pdf_docs[:1])
                        if not test_text.strip():
                            st.warning("PDF appears empty or has no extractable text.")
                        else:
                            st.success(f"PDFs indexed — {len(get_text_chunks(test_text))} chunks created")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Upload at least one PDF first.")

        # CSV export
        if st.session_state.conversation_history:
            df = pd.DataFrame(
                st.session_state.conversation_history,
                columns=["Question", "Answer", "Model", "Timestamp", "PDF Names"],
            )
            csv = df.to_csv(index=False)
            st.download_button("📥 Download History (CSV)", csv, "chat_history.csv", "text/csv")

    # Display chat history
    for q, a, m, t, p in st.session_state.conversation_history:
        st.markdown(f'<div class="chat-message user"><div class="message">🧑 {q}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chat-message bot"><div class="message">🤖 {a}</div></div>', unsafe_allow_html=True)

    # User input
    user_question = st.chat_input("Ask a question about your PDFs")

    if user_question and pdf_docs:
        with st.spinner("Searching documents and generating answer..."):
            try:
                answer = query_documents(user_question, pdf_docs)
                pdf_names = ", ".join([pdf.name for pdf in pdf_docs])

                st.session_state.conversation_history.append((
                    user_question,
                    answer,
                    "Llama 3.3 70B",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    pdf_names,
                ))
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
    elif user_question and not pdf_docs:
        st.warning("Upload a PDF first, then ask questions.")


if __name__ == "__main__":
    main()