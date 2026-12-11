import os
import sys

# Ensure src directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from src.config import VECTOR_STORE_DIR, OLLAMA_LLM_MODEL, OLLAMA_EMBEDDING_MODEL
except ImportError:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "vector_store")
    OLLAMA_LLM_MODEL = "llama3"
    OLLAMA_EMBEDDING_MODEL = "all-minilm"

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain.chains import RetrievalQA

print("🖨️ Initializing Ollama embedding engine...")
embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)

print(f"🗄️ Connecting to vector store at '{VECTOR_STORE_DIR}'...")
vector_db = Chroma(
    persist_directory=VECTOR_STORE_DIR,
    embedding_function=embeddings
)

print(f"🧠 Initializing Ollama LLM ({OLLAMA_LLM_MODEL})...")
llm = OllamaLLM(model=OLLAMA_LLM_MODEL)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

print("\n✨ Study Buddy AI is ready! Type 'exit' to stop.")

def query_loop():
    while True:
        user_question = input("\n📝 Ask a question: ").strip()
        if not user_question:
            continue
        if user_question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break

        print("🔍 Searching your study documents and synthesizing response...")
        try:
            response = qa_chain.invoke(user_question)
            print("\n💡 ---- ANSWER ----")
            print(response.get("result", ""))
            print("\n📚 ---- SOURCES ----")
            for idx, doc in enumerate(response.get("source_documents", []), 1):
                src = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "N/A")
                print(f"[{idx}] {os.path.basename(src)} (Page {page})")
            print("-------------------")
        except Exception as e:
            print(f"❌ Error during generation: {e}")

if __name__ == "__main__":
    query_loop()