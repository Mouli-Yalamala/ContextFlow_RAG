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

---

