import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import re
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

# Check if the key was successfully loaded
if api_key is None:
    raise ValueError("GROQ_API_KEY environment variable not found. Please set it in your .env file.")

# Use the Python variable (api_key) when initializing the client


# === Configuration ===
FAISS_INDEX_PATH = 'faiss_index_final_chunk_text.index'
METADATA_PATH = 'metadata_full_chunk_text.pkl'
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2' # Replace with your Groq API key
GROQ_MODEL = 'llama-3.1-8b-instant'  # Choose your Groq model
TOP_K = 5  # Number of chunks to retrieve

# === Load Vector DB and Metadata ===
def load_vector_db_and_metadata(faiss_path, metadata_path):
    index = faiss.read_index(str(faiss_path))
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    return index, metadata

# === Initialize embedding model and Groq client ===
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
groq_client = Groq(api_key=api_key)

# === Simple informal chat detection ===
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

# === Retrieval function ===
def retrieve_relevant_chunks(query, index, metadata, top_k=TOP_K):
    query_emb = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_emb).astype('float32'), top_k)

    retrieved = []
    for idx in indices[0]:
        if idx == -1:
            continue  # no result
        meta = metadata[idx]
        chunk_text = meta.get('text', '[chunk text not available]')
        retrieved.append({'meta': meta, 'text': chunk_text})
    return retrieved

# === Build prompt for LLM (with conversation history) ===
def build_messages(conversation_history, is_chat_mode):
    if is_chat_mode:
        system_content = (
            "You are a friendly, conversational assistant. Engage naturally and politely in chit-chat, "
            "greeting the user, answering casual questions, or making small talk. "
            "Be warm and personable."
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

# === Query Groq LLM with conversation history ===
def generate_answer_with_memory(conversation_history, is_chat_mode, model=GROQ_MODEL):
    messages = build_messages(conversation_history, is_chat_mode)
    response = groq_client.chat.completions.create(
        model=model,
        messages=messages
    )
    return response.choices[0].message.content.strip()

# === Main chat logic with memory and chit-chat detection ===
def rag_chat_with_memory(user_input, index, metadata, conversation_history, max_history=10):
    chat_mode = is_informal_chat(user_input)

    if chat_mode:
        # Informal chat: just append user message and get chatty reply
        conversation_history.append({"role": "user", "content": user_input})
        answer = generate_answer_with_memory(conversation_history, is_chat_mode=True)
        conversation_history.append({"role": "assistant", "content": answer})
        return answer, [], conversation_history

    else:
        # QA mode with retrieval
        chunks = retrieve_relevant_chunks(user_input, index, metadata, top_k=TOP_K)
        if not chunks:
            answer = "Sorry, I couldn't find relevant information."
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": answer})
            return answer, chunks, conversation_history

        context_text = "\n\n".join([chunk['text'] for chunk in chunks])
        
        # Maintain limited conversation history length
        if len(conversation_history) > max_history:
            conversation_history = conversation_history[-max_history:]

        # Append the RAG context and question as the latest user message
        rag_user_message = (
            f"CONTEXT:\n{context_text}\n\nQUESTION:\n{user_input}\n\nAnswer:"
        )
        conversation_history.append({"role": "user", "content": rag_user_message})

        # Generate answer with context
        answer = generate_answer_with_memory(conversation_history, is_chat_mode=False)
        conversation_history.append({"role": "assistant", "content": answer})
        return answer, chunks, conversation_history

# === Load resources before chat ===
index, metadata = load_vector_db_and_metadata(FAISS_INDEX_PATH, METADATA_PATH)

# === Main interactive chat loop ===
if __name__ == "__main__":
    print("Welcome to your RAG chatbot! Type your questions below.")
    print("Type 'bye' or 'quit' to exit.")

    conversation_history = []

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ['bye', 'quit', 'exit']:
            print("Chatbot: Goodbye! Have a great day.")
            break

        answer, retrieved_chunks, conversation_history = rag_chat_with_memory(
            user_input, index, metadata, conversation_history
        )

        print("\nChatbot:", answer)

        if retrieved_chunks:
            print("\nSources:")
            for i, chunk in enumerate(retrieved_chunks, 1):
                meta = chunk['meta']
                print(f"{i}. Article: {meta.get('article_title', 'N/A')}, Chunk idx: {meta.get('chunk_index', '?')}, Source file: {meta.get('source_file', 'N/A')}")
