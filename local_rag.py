from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    # Combines all retrieved document text chunks with spacing
    return "\n\n".join(doc.page_content for doc in docs)

def run_free_local_rag(pdf_path: str, user_query: str):
    print("⏳ Reading PDF file directly...")
    reader = PdfReader(pdf_path)
    docs = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            docs.append(Document(page_content=text))
            
    # Text split strategy
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    splits = text_splitter.split_documents(docs)
    print(f"✅ Text broken down into {len(splits)} chunks.")

    # 1. Local Free Embedding Engine
    print("⏳ Generating local vector embeddings...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # 2. Local Vector Store Indexing
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings,
        persist_directory="./local_chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. Local LLM Initialization
    print("⏳ Loading local LLM engine...")
    llm = ChatOllama(model="llama3.2:3b", temperature=0)
    
    # Clean system prompt layout
    system_prompt = (
        "You are a helpful local assistant. Answer the question using ONLY the provided "
        "context chunks. If you cannot find the answer in the context, say you don't know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )
    prompt = ChatPromptTemplate.from_template(system_prompt)

    # 4. Clean LCEL Chain Construction (No legacy chains needed)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("🔎 Running local vector search and processing...")
    response = rag_chain.invoke(user_query)
    
    return response

if __name__ == "__main__":
    sample_pdf = "Form_pdf_547465600060925.pdf" 
    query = "What specific schedules, sections, or financial interests are listed in this form?"
    
    try:
        answer = run_free_local_rag(sample_pdf, query)
        print("\n🤖 Local Free AI Response:\n", answer)
    except Exception as e:
        print(f"\n❌ Pipeline Error: {e}")
