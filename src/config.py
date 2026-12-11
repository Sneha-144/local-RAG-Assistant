import os

# Root directory of the Multi-PDF Study Buddy project
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data Directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SOURCE_DOCS_DIR = os.path.join(DATA_DIR, "source_docs")
REFERENCES_DIR = os.path.join(DATA_DIR, "references")

# Vector Store Directory
VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "vector_store")

# Evaluation Directory
EVALUATION_DIR = os.path.join(PROJECT_ROOT, "evaluation")
EVAL_SET_PATH = os.path.join(EVALUATION_DIR, "eval_set.json")
EVAL_REPORT_PATH = os.path.join(EVALUATION_DIR, "rag_performance_report.json")

# Model Configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_EMBEDDING_MODEL = "all-minilm"
OLLAMA_LLM_MODEL = "llama3"

# Chunking Parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
