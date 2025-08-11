import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
import os

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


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
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store


def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. Make sure to:
    
    1. Provide all relevant information with proper structure
    2. If the answer is not available in the provided context, clearly state that
    3. Do not provide incorrect information
    
    You are analyzing uploaded PDF documents. If they are financial reports:
    - Perform financial analysis based on the financial statements
    - Evaluate related party transactions
    - Identify any potential financial improprieties
    - Analyze increases in the remuneration of key management personnel

    Context:\n {context}?\n
    Question:\n {question}?\n

    Answer:
    """

    model = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain


def user_input(user_question, pdf_docs, conversation_history):
    if pdf_docs is None:
        st.warning("Please upload PDF files before processing.")
        return

    text_chunks = get_text_chunks(get_pdf_text(pdf_docs))
    get_vector_store(text_chunks)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)

    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)

    user_question_output = user_question
    response_output = response["output_text"]
    pdf_names = [pdf.name for pdf in pdf_docs] if pdf_docs else []
    conversation_history.append((
        user_question_output,
        response_output,
        "Llama 3.3 70B",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ", ".join(pdf_names)
    ))

    # Render latest Q&A
    st.markdown(
        f"""
        <div class="chat-message user">
            <div class="avatar">
                <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
            </div>    
            <div class="message">{user_question_output}</div>
        </div>
        <div class="chat-message bot">
            <div class="avatar">
                <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp">
            </div>
            <div class="message">{response_output}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Render history (skip latest since we just rendered it)
    if len(conversation_history) > 1:
        for question, answer, model_name, timestamp, pdf_name in reversed(conversation_history[:-1]):
            st.markdown(
                f"""
                <div class="chat-message user">
                    <div class="avatar">
                        <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
                    </div>    
                    <div class="message">{question}</div>
                </div>
                <div class="chat-message bot">
                    <div class="avatar">
                        <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp">
                    </div>
                    <div class="message">{answer}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # CSV download
    if len(st.session_state.conversation_history) > 0:
        df = pd.DataFrame(
            st.session_state.conversation_history,
            columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"],
        )
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>Download conversation history as CSV</button></a>'
        st.sidebar.markdown(href, unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="PDF RAG Pipeline", page_icon="📚")

    # Chat UI styling
    st.markdown(
        """
        <style>
            .chat-message {padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex;}
            .chat-message.user {background-color: #2b313e;}
            .chat-message.bot {background-color: #475063;}
            .chat-message .avatar {width: 20%;}
            .chat-message .avatar img {max-width: 78px; max-height: 78px; border-radius: 50%; object-fit: cover;}
            .chat-message .message {width: 80%; padding: 0 1.5rem; color: #fff;}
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
                            st.success("PDFs indexed — ask away!")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Upload at least one PDF first.")

    user_question = st.text_input("Ask a question about your PDFs")

    if user_question and pdf_docs:
        user_input(user_question, pdf_docs, st.session_state.conversation_history)


if __name__ == "__main__":
    main()