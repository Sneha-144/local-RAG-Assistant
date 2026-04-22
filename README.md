# Local-RAG-Textbook-Assistant
A private, local Retrieval-Augmented Generation (RAG) system built to chat with a 1,200-page Database Systems textbook.

### Key Features
* **100% Local:** Uses Ollama (Llama 3) and HuggingFace embeddings—no data leaves your machine.
* **Smart Search:** Semantic search via ChromaDB to find concepts like "Normalization" or "ACID properties" without exact keyword matches.
* **Grounding:** Eliminates AI hallucinations by forcing the model to answer only using the provided textbook context.

### Tech Stack
* **Language:** Python 3.12
* **Framework:** LangChain & LangChain-Classic
* **Vector DB:** ChromaDB
* **LLM:** Ollama (Llama 3)
* **Embeddings:** sentence-transformers/all-MiniLM-L6-v2