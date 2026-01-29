# 📚 ContextFlow RAG
**A scalable Retrieval-Augmented Generation (RAG) system built to answer queries using cleaned, structured Wikipedia data.**  
This project demonstrates a full end-to-end pipeline: data extraction → chunking → embedding → FAISS vector search → LLM-based answer generation.

---

## 🚀 Features

### 🔍 1. Wikipedia Text Extraction  
Uses an enhanced version of **WikiExtractor V2** to extract, clean, and structure text from Wikipedia dumps.

### 🧩 2. Intelligent Text Chunking  
Splits extracted wiki articles into high-quality chunks suitable for embedding models and semantic retrieval.

### 🧠 3. Vector Embeddings  
Generates dense embeddings for each chunk using modern embedding models.

### 📦 4. FAISS Vector Database  
Stores embeddings in a **FAISS index** for high-performance semantic search over large corpora.

### 💡 5. RAG Answering Pipeline  
Retrieves top-k relevant chunks → feeds into an LLM → produces grounded, context-aware responses.

## 📁 Project Folder Structure

```
ContextFlow_RAG/
│
├── backend.py                   # Main RAG pipeline / API logic
├── model.py                     # Embedding + LLM functions
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignored large files / environments
├── README.md                    # Project documentation
│
├── Wikiextractor-V2/            # External extraction tool (ignored in git)
├── venv/                        # Local virtual environment (ignored)
├── __pycache__/                 # Python cache (ignored)
├── extracted_wiki/              # Wiki chunks (ignored)
├── faiss_index_*.index          # FAISS vector DB (removed from git)
├── metadata_full_*.pkl          # Chunk metadata (removed from git)
└── simplewiki-*.xml             # Wikipedia dump (removed from git)
```



All large data folders are **ignored from GitHub** and can be rebuilt using the provided scripts.

---

## ⚡ Installation

```bash
git clone https://github.com/Mouli-Yalamala/ContextFlow_RAG.git
cd ContextFlow_RAG
pip install -r requirements.txt
```

## 🏗️ Rebuilding the Vector Database (FAISS)

Large files like the FAISS index and metadata were removed from GitHub.  
You can regenerate them locally by following these steps.

---

### 1️⃣ Download Wikipedia Dump

```bash
wget https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2
```

### 2️⃣ Extract Using WikiExtractor V2

```bash
python Wikiextractor-V2/wikiextractor.py simplewiki-latest-pages-articles.xml.bz2 -o extracted_wiki/
```
This produces cleaned text chunks inside the extracted_wiki/ directory.

### 3️⃣ Build Embeddings + FAISS

Use your script to generate embeddings, metadata, and the FAISS vector index:

```bash
python build_index.py
```

This will create:

- `faiss_index_final_chunk_text.index`
- `metadata_full_chunk_text.pkl`

---

## ▶️ Running the RAG System

### Start the backend server

```bash
python backend.py
```

This launches your RAG backend (API).
---

## ❗ Why FAISS / Metadata / Wikipedia Dump Are Not Uploaded

GitHub does **not allow files larger than 100MB**, and this project generates very large artifacts:

- **1.5 GB** — Wikipedia dump  
- **500 MB** — FAISS vector database  
- **270 MB** — Metadata  
- **100+ MB** — Extracted Wikipedia chunks  

These files are **auto-generated** during preprocessing and indexing.  
The repository contains all the source code necessary to **rebuild** them.

---

## 🛡️ .gitignore (Key Entries)

```gitignore
*.xml
*.bz2
*.index
*.pkl
extracted_wiki/
venv/
__pycache__/
.env
Wikiextractor-V2/
```

---

## ✨ Author

**Mouli Yalamala**  
AI/ML Developer | RAG Systems | NLP  
GitHub: https://github.com/Mouli-Yalamala

---

## ⭐ Support

If you find this project useful, consider **starring the repository**!

