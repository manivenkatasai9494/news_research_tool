import os
import streamlit as st
import pickle
import time
from dotenv import load_dotenv

# Modern 2025 Imports
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="RockyBot: 2025 Fast Mode", layout="wide")
st.title("RockyBot: Gemini 2.5 Fast Research Tool 📈")

# Sidebar for URL inputs
st.sidebar.title("News Article URLs")
urls = []
for i in range(2): 
    url = st.sidebar.text_input(f"URL {i+1}", key=f"url_{i}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_local_store.pkl"
main_placeholder = st.empty()

# FIX: Force HuggingFace to use CPU to avoid NotImplementedError
model_kwargs = {'device': 'cpu'}
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs=model_kwargs
)

if process_url_clicked:
    # FIX: Add Headers to bypass 403 Forbidden Security Blocks
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
    }
    
    loader = UnstructuredURLLoader(
        urls=[u for u in urls if u],
        headers=headers
    )
    
    main_placeholder.text("Data Loading... Started... ✅")
    data = loader.load()

    # Split Data
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    main_placeholder.text("Text Splitting... Started... ✅")
    docs = text_splitter.split_documents(data)

    # Create Local Embeddings (Fast and 100% Free)
    vectorstore = FAISS.from_documents(docs, embeddings)
    main_placeholder.text("Building FAISS Index... ✅")
    
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)
    st.sidebar.success("Local Index Created Successfully!")

# Ask Question
query = st.text_input("Question: ")

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            
            # Use Gemini 2.5 Flash Lite (Fastest & Free Stable Version)
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
            
            system_prompt = (
                "You are a financial research assistant. Use the following context to answer the question."
                "Include source links at the end of your answer."
                "\n\n"
                "{context}"
            )
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])

            combine_docs_chain = create_stuff_documents_chain(llm, prompt)
            retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
            
            response = retrieval_chain.invoke({"input": query})
            
            st.header("Answer")
            st.write(response["answer"])
    else:
        st.error("Index not found. Please input URLs and click 'Process' first.")