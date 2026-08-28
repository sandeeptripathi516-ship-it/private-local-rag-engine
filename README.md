# 🔒 Secure Local RAG Knowledge Engine

A fully localized, production-ready Retrieval-Augmented Generation (RAG) web application built using **LangChain (LCEL)**, **Ollama**, and **ChromaDB**. This application allows users to securely upload sensitive documents (such as tax files or payslips) and run advanced semantic audits completely offline without leaking data to external servers or APIs.

## 🚀 Key Architectural Features
- **100% Private Processing:** No cloud API dependencies (OpenAI/Anthropic). All inference and vector operations are executed natively on local client hardware.
- **State-Cached Vector Pipeline:** Implemented intelligent Streamlit `session_state` parameters to ensure large documents (tested up to 24MB) are chunked and embedded only once per upload session, maximizing user execution speed.
- **Dynamic Context Merging & Safety Caching:** Built automated repository purging utilities using Python `shutil` mechanisms to automatically wipe the active database cache folder (`local_chroma_db`) upon new file synchronization, preventing cross-document data leakage.
- **Modern LCEL Infrastructure:** Implemented LangChain Expression Language primitives to construct decoupled, pipe-driven logical chains (`|`) bypassing sunsetted legacy packages.

## 🛠️ The Tech Stack
- **Language:** Python 3.12
- **Orchestration:** LangChain Core, LangChain Ollama
- **Local Model (LLM):** Llama 3.2 (3B Parameters via Ollama)
- **Local Embeddings:** Nomic Embed Text
- **Vector Database:** ChromaDB (Serverless Local Storage Instance)
- **User Interface:** Streamlit Framework

## ⚙️ Step-by-Step Local Deployment Installation

### 1. System Requirements & Core Prerequisite Software
- Ensure you have **Python 3.12** installed on your system.
- Download and launch the official desktop client from [Ollama.com](https://ollama.com).

### 2. Pull the Open-Source Vector & Inference Models
Open your system terminal and execute the following commands to download the weights onto your hard drive:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 3. Clone and Setup Environment Foundations
```bash
# Clone the repository
git clone https://github.com/sandeeptripathi516-ship-it/private-local-rag-engine.git
cd private-local-rag-engine

# Initialize and activate isolated workspace environment
python -m venv rag-env
source rag-env/bin/activate  # On Windows use: rag-env\Scripts\activate

# Install all necessary decoupled package dependencies
pip install streamlit pypdf langchain-core langchain-chroma langchain-ollama
```

### 4. Fire Up the Web UI Engine
```bash
streamlit run app.py
```
Your local system worker will initialize and launch your default web browser tracking module at `http://localhost:8501`. Drop your digital PDFs into the sidebar workspace layout and begin querying!
