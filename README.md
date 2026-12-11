# Multi-PDF Study Buddy RAG

A private, fully local Retrieval-Augmented Generation (RAG) assistant for asking questions across course PDFs: textbooks, syllabi, lecture notes and cheat sheets.

## Key features
- **Fully local and private:** Ollama runs the LLM (`llama3`) and the embeddings (`all-minilm`). No cloud API keys, and no data leaves your machine.
- **Multi-document ingestion:** indexes every PDF in `data/source_docs/` into ChromaDB, keeping the source file and page for each chunk.
- **Hybrid retrieval:** BM25 keyword search and dense vector search, fused with reciprocal rank fusion (`EnsembleRetriever`, 0.5/0.5 weights).
- **Multi-turn chat:** conversational memory, so follow-up questions work.
- **Browser chat UI:** a Streamlit app that shows the retrieved chunks with their source file and page.
- **Evaluation harness:** generates question/answer pairs from the PDFs with the local LLM and runs them through retrieval. It currently has 3 items. Scoring (recall@k, faithfulness) is next on the roadmap.

## Project structure
```text
├── main.py                    # Launcher: chat, query, ingest, evaluate
├── requirements.txt
├── src/
│   ├── config.py              # Paths, model names, chunk settings
│   ├── ingest.py              # Load PDFs, chunk, index into ChromaDB
│   ├── query.py               # Single-turn QA with sources
│   └── chat.py                # Hybrid retriever + conversational chain
├── frontend/
│   └── app.py                 # Streamlit chat UI
├── evaluation/
│   ├── generate_eval.py       # Builds eval_set.json from the PDFs
│   ├── run_rag_evaluation.py  # Runs the eval set through retrieval + LLM
│   ├── eval_set.json
│   └── rag_performance_report.json
└── data/source_docs/          # Put your PDFs here (not committed)
```

## Quickstart

### 1. Prerequisites
Install [Ollama](https://ollama.com/) and pull the models:
```bash
ollama pull llama3
ollama pull all-minilm
```

### 2. Set up the environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Add documents and build the index
Copy your PDFs into `data/source_docs/`, then:
```bash
python src/ingest.py
```

### 4. Chat in the browser
```bash
streamlit run frontend/app.py
```
This opens the chat UI at http://localhost:8501.

### 5. Or use the terminal launcher
```bash
python main.py          # menu: [1] Chat  [2] Query  [3] Ingest  [4] Evaluate
python main.py chat     # or pick a mode directly
```

## Roadmap
- Score the evaluation: retrieval recall@k for dense vs. BM25 vs. hybrid, and answer faithfulness
- Keep source metadata on BM25 hits so every answer cites file and page
- Unit tests and CI
