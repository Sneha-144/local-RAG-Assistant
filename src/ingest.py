import os
import sys
from dotenv import load_dotenv

# Ensure src directory is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from src.config import SOURCE_DOCS_DIR, VECTOR_STORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP, OLLAMA_EMBEDDING_MODEL
except ImportError:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    SOURCE_DOCS_DIR = os.path.join(PROJECT_ROOT, "data/source_docs")
    VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "vector_store")
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 150
    OLLAMA_EMBEDDING_MODEL = "all-minilm"

print("🚀 Launching Multi-PDF Ingestion Pipeline...")

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

load_dotenv()

if not os.path.exists(SOURCE_DOCS_DIR):
    print(f"❌ Error: Directory '{SOURCE_DOCS_DIR}' not found.")
else:
    # 1. Use DirectoryLoader to automatically find and read ALL PDFs
    print(f"📂 Scanning '{SOURCE_DOCS_DIR}' for study documents...")
    loader = DirectoryLoader(SOURCE_DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    pages = loader.load()
    print(f"📋 Loaded {len(pages)} total pages from your study files.")

    # 2. Split pages into manageable text blocks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(pages)
    print(f"✂️  Split documents into {len(chunks)} text chunks.")

    # 3. Initialize Ollama embedding engine
    print(f"🖨️ Initializing Ollama embedding engine ({OLLAMA_EMBEDDING_MODEL})...")
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)

    # 4. Connect to Chroma vector store
    print(f"🗄️ Connecting to vector store at '{VECTOR_STORE_DIR}'...")
    vector_db = Chroma(
        persist_directory=VECTOR_STORE_DIR,
        embedding_function=embeddings
    )

    # 5. Ingest chunks in stable batches
    print("⏳ Embedding and indexing chunks into ChromaDB...")
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vector_db.add_documents(batch)
        print(f"  📦 Ingested chunks {i} to {min(i + batch_size, len(chunks))}/{len(chunks)}")

    print(f"\n🎉 Success! Your Multi-PDF Study Buddy database is indexed and saved in '{VECTOR_STORE_DIR}'.")