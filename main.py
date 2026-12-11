#!/usr/bin/env python3
"""
Multi-PDF Study Buddy RAG — Unified Launcher
"""
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

def print_banner():
    print("=" * 65)
    print("📚 Multi-PDF Study Buddy RAG — Control Center")
    print("=" * 65)
    print("Available Modes:")
    print("  [1] Chat      - Interactive continuous terminal chat with memory")
    print("  [2] Query     - Single-question query test")
    print("  [3] Ingest    - Ingest and index PDFs from data/source_docs/")
    print("  [4] Evaluate  - Run RAG benchmark evaluation")
    print("  [5] Exit")
    print("=" * 65)

def main():
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    else:
        print_banner()
        mode = input("Select an option (1-5): ").strip().lower()

    if mode in ['1', 'chat']:
        from src.chat import start_chat_session
        start_chat_session()
    elif mode in ['2', 'query']:
        from src.query import query_loop
        query_loop()
    elif mode in ['3', 'ingest']:
        import subprocess
        subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "src/ingest.py")])
    elif mode in ['4', 'eval', 'evaluate']:
        import subprocess
        subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "evaluation/run_rag_evaluation.py")])
    elif mode in ['5', 'exit', 'quit', 'q']:
        print("Goodbye!")
    else:
        print(f"Unknown mode '{mode}'. Choose 1, 2, 3, 4, or 5.")

if __name__ == "__main__":
    main()
