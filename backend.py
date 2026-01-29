import os,re
import uuid
import pickle
import faiss
import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from groq import Groq
from dotenv import load_dotenv

# === Load ENV & Initialize ===
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if api_key is None:
    raise ValueError("GROQ_API_KEY environment variable not found.")

FAISS_INDEX_PATH = 'faiss_index_final_chunk_text.index'
METADATA_PATH = 'metadata_full_chunk_text.pkl'
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
GROQ_MODEL = 'llama-3.1-8b-instant'
TOP_K = 5

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
groq_client = Groq(api_key=api_key)
index = faiss.read_index(FAISS_INDEX_PATH)
with open(METADATA_PATH, 'rb') as f:
    metadata = pickle.load(f)

# === Session (History) Handling ===
# Simple in-memory store: for production, use Redis/PostgreSQL
session_histories: Dict[str, List[Dict[str, Any]]] = {}

# === FastAPI App ===
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

class ChatRequest(BaseModel):
    message: str
    session_id: str = None  # Client can provide, otherwise new session created

class ChatResponse(BaseModel):
    response: str
    sources: List[Dict[str, Any]]
    session_id: str

# === Helper Functions ===

def is_informal_chat(user_input):
    informal_patterns = [
        r'\bhi\b', r'\bhello\b', r'\bhey\b',
        r'\bgood morning\b', r'\bgood afternoon\b', r'\bgood evening\b',
        r'\bhow are you\b', r'\bwhat\'s up\b', r'\bhow\'s it going\b',
        r'\bthank you\b', r'\bthanks\b',
        r'\bbye\b', r'\bsee you\b',
        r'\bwhat\'s your name\b', r'\btell me a joke\b',
    ]
    user_input_lower = user_input.lower()
    return any(re.search(pattern, user_input_lower) for pattern in informal_patterns)


def retrieve_relevant_chunks(query, top_k=TOP_K):
    query_emb = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_emb).astype('float32'), top_k)
    retrieved = []
    for idx in indices[0]:
        if idx == -1:
            continue
        meta = metadata[idx]
        chunk_text = meta.get('text', '[chunk text not available]')
        retrieved.append({'meta': meta, 'text': chunk_text})
    return retrieved

def build_messages(conversation_history, is_chat_mode):
    if is_chat_mode:
        system_content = (
            "You are a friendly, conversational assistant. Engage naturally and politely in chit-chat, "
            "greeting the user, answering casual questions, or making small talk. "
            "Be warm and personable."
            "Understnad the spelling mistkaes and give response according to it"
        )
    else:
        system_content = (
            "You are a highly intelligent, helpful, and precise assistant designed to answer user queries "
            "using ONLY the supplied contextual information. Your answers must be factual, concise, and clear. "
            "If the answer cannot be found within the context, admit you do not have enough information rather than guessing. "
            "Use bullet points or numbered lists when useful. Maintain a professional and friendly tone."
        )
    messages = [{"role": "system", "content": system_content}]
    messages.extend(conversation_history)
    return messages

def generate_answer_with_memory(conversation_history, is_chat_mode):
    messages = build_messages(conversation_history, is_chat_mode)
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL, messages=messages
    )
    return response.choices[0].message.content.strip()

def rag_chat_with_memory(user_input, conversation_history, max_history=10):
    chat_mode = is_informal_chat(user_input)
    if chat_mode:
        conversation_history.append({"role": "user", "content": user_input})
        answer = generate_answer_with_memory(conversation_history, is_chat_mode=True)
        conversation_history.append({"role": "assistant", "content": answer})
        return answer, [], conversation_history
    else:
        chunks = retrieve_relevant_chunks(user_input)
        if not chunks:
            answer = "Sorry, I couldn't find relevant information."
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": answer})
            return answer, chunks, conversation_history
        context_text = "\n\n".join([chunk['text'] for chunk in chunks])
        if len(conversation_history) > max_history:
            conversation_history = conversation_history[-max_history:]
        rag_user_message = (
            f"CONTEXT:\n{context_text}\n\nQUESTION:\n{user_input}\n\nAnswer:"
        )
        conversation_history.append({"role": "user", "content": rag_user_message})
        answer = generate_answer_with_memory(conversation_history, is_chat_mode=False)
        conversation_history.append({"role": "assistant", "content": answer})
        return answer, chunks, conversation_history

# === API Route ===

@app.post('/chat', response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    # Manage session
    session_id = request.session_id or str(uuid.uuid4())
    history = session_histories.get(session_id, [])

    # Run pipeline
    answer, chunks, updated_history = rag_chat_with_memory(request.message, history)
    session_histories[session_id] = updated_history

    # Format sources
    sources = [
        {
            "article_title": chunk['meta'].get('article_title', 'N/A'),
            "chunk_index": chunk['meta'].get('chunk_index', '?'),
            "source_file": chunk['meta'].get('source_file', 'N/A')
        }
        for chunk in chunks
    ]
    return ChatResponse(
        response=answer, sources=sources, session_id=session_id
    )
