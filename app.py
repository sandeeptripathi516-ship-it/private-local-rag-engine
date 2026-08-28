import os
import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="Private Multi-Doc AI", page_icon="🔒", layout="wide")
st.title("🔒 Private Local RAG Knowledge Engine")
st.subheader("Upload files via UI or chat securely with documents in your workspace.")

DB_DIR = "./local_chroma_db"

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Optimized processing handling both folder files and web uploaded files
def process_documents(uploaded_files=None):
    all_docs = []
    
    # 1. Process files uploaded directly via the UI
       # 1. Process files uploaded directly via the UI
    if uploaded_files:
        for uploaded_file in uploaded_files:
            try:
                reader = PdfReader(uploaded_file)
                for page_index, page in enumerate(reader.pages):
                    text = page.extract_text()
                    
                    # --- ADD THIS CHECK LINE TO DEBUG ---
                    print(f"📄 DEBUG: Extracted text from {uploaded_file.name} Page {page_index+1}:\n{text[:500]}")
                    # -------------------------------------
                    
                    if text:
                        all_docs.append(Document(
                            page_content=text, 
                            metadata={"source": uploaded_file.name, "page": page_index + 1}
                        ))

            except Exception as e:
                st.error(f"Error parsing uploaded file {uploaded_file.name}: {e}")

    # 2. Also check and scan the local folder for PDFs
    folder_files = [f for f in os.listdir(".") if f.endswith(".pdf")]
    for pdf_file in folder_files:
        try:
            reader = PdfReader(pdf_file)
            for page_index, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    all_docs.append(Document(
                        page_content=text, 
                        metadata={"source": pdf_file, "page": page_index + 1}
                    ))
        except Exception as e:
            st.error(f"Error parsing folder file {pdf_file}: {e}")
            
    if not all_docs:
        return None

    # Text Splitting Engine
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    splits = text_splitter.split_documents(all_docs)
    
    # --- Clear Old Vector Cache Folder ---
    import shutil
    if os.path.exists(DB_DIR):
        try:
            shutil.rmtree(DB_DIR)
        except Exception:
            pass
    # -------------------------------------

    # Generate embeddings and initialize localized vector index
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})


# --- Sidebar Controls ---
with st.sidebar:
    st.header("🗂️ Document Manager")
    
    # NEW FEATURE: Interactive drag and drop file uploader box
    uploaded_files = st.file_uploader(
        "Upload PDF files directly:", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    
    # List active folder files found by the script
    current_folder_files = [f for f in os.listdir(".") if f.endswith(".pdf")]
    if current_folder_files:
        st.info(f"Detected {len(current_folder_files)} background file(s) in project folder.")

    # Re-index button action
     # Automated Syncing (No button required)
    # Smart Caching Loop: Only embeds data ONCE when files change
    if uploaded_files or current_folder_files:
        # Check if the database has already been built for this specific upload session
        if "retriever" not in st.session_state:
            with st.spinner("⚡ Auto-Syncing: Slicing and embedding documents locally (This happens only ONCE)..."):
                retriever = process_documents(uploaded_files)
                if retriever:
                    st.session_state["retriever"] = retriever
                    st.success("✅ Document database cached successfully!")
                else:
                    st.error("Failed to extract data. Ensure your PDFs contain readable text.")
        else:
            st.success("⚡ System Ready: Using cached text database.")



# --- Main Interface & Chat Architecture ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "Hello! Drop your PDFs in the sidebar, click sync, and ask me anything!"}]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if user_query := st.chat_input("Ask a question about your documents..."):
    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        if "retriever" not in st.session_state:
            retriever = process_documents(uploaded_files)
            if retriever:
                st.session_state["retriever"] = retriever
            else:
                st.error("The vector index is empty. Please upload a PDF file in the sidebar and click 'Sync & Build Vector Index'.")
                st.stop()

        with st.spinner("Analyzing text vectors natively..."):
            try:
                llm = ChatOllama(model="llama3.2:3b", temperature=0)
                system_prompt = (
                    "You are an expert Indian Income Tax & Financial Planning Advisor. "
                    "Analyze the user's specific payslip or CTC details provided in the context below "
                    "and combine them with your comprehensive internal knowledge of Indian tax rules "
                    "(such as the Old and New tax regimes, Section 80C, 80D, 24b, and HRA exemptions) "
                    "to provide actionable, specific advice on how they can save more on TDS.\n\n"
                    "If the context does not contain specific salary values, use realistic standard tax benchmarks "
                    "to explain the strategies clearly.\n\n"
                    "Context from Documents:\n{context}\n\n"
                    "User Question: {question}"
                )

                prompt = ChatPromptTemplate.from_template(system_prompt)
                
                rag_chain = (
                    {"context": st.session_state["retriever"] | format_docs, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                response = rag_chain.invoke(user_query)
                st.write(response)
                st.session_state["messages"].append({"role": "assistant", "content": response})
                
            except Exception as e:
                st.error(f"Inference processing error: {e}")
