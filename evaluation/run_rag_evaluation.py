import os
import json
print("🚀 Launching Automated RAG Evaluation System...")

# Clean, modern imports from the langchain_ollama and langchain_community packages
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM, OllamaEmbeddings

def evaluate_rag_pipeline():
    # Dynamically locate project root
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(cur_dir)

    # 1. Load your generated evaluation dataset
    eval_file = os.path.join(cur_dir, "eval_set.json")
    if not os.path.exists(eval_file):
        eval_file = os.path.join(project_root, "eval_set.json")
        if not os.path.exists(eval_file):
            print(f"❌ Error: 'eval_set.json' not found in evaluation/ folder. Run 'generate_eval.py' first.")
            return

    with open(eval_file, "r", encoding="utf-8") as f:
        eval_set = json.load(f)
    
    print(f"📋 Successfully loaded {len(eval_set)} evaluation test items from {eval_file}.\n")

    # 2. Re-connect to your local Chroma Vector DB 
    print("🖨️ Initializing Ollama native text embedding engine...")
    embeddings = OllamaEmbeddings(model="all-minilm")
    
    # Points to vector_store directory
    persist_directory = os.path.join(project_root, "vector_store")
    if not os.path.exists(persist_directory):
        persist_directory = os.path.join(project_root, "db")
    print(f"🗄️ Connecting to local Chroma vector database at '{persist_directory}'...")
    
    try:
        vector_db = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
        retriever = vector_db.as_retriever(search_kwargs={"k": 2}) # Pulls top 2 most relevant text blocks
    except Exception as e:
        print(f"❌ Database Connection Error: {e}")
        return

    # 3. Spin up your local Llama3 engine to formulate responses
    print("🧠 Warming up local llama3 model for testing...")
    llm = OllamaLLM(model="llama3", temperature=0.0) # 0.0 temperature ensures factual consistency

    rag_results = []

    # 4. Automate the complete evaluation loop
    print("\n🏁 Starting stress-test across your evaluation items...\n")
    for idx, item in enumerate(eval_set):
        question = item["question"]
        ground_truth = item["reference_answer"]
        source_page = item.get("source_file", "Unknown Page")

        print(f"🔄 Test Item {idx+1}/{len(eval_set)}: Testing question from {source_page}")
        
        try:
            # Step A: Retrieve the most relevant text chunks from your local database
            retrieved_docs = retriever.invoke(question)
            retrieved_context = "\n\n".join([doc.page_content for doc in retrieved_docs])
            
            # Step B: Format the strict RAG query prompt
            rag_prompt = f"""You are a helpful assistant answering an exam question. 
Answer the question below using ONLY the provided text chunks. If the text does not contain the answer, say "I cannot find the answer in the retrieved context."

--- RETRIEVED CONTEXT CHUNKS ---
{retrieved_context}
--- END CONTEXT CHUNKS ---

Question: {question}
Answer:"""

            # Step C: Have Llama3 generate the answer based on retrieved documents
            rag_response = llm.invoke(rag_prompt).strip()
            
            # Save data to verify performance later
            rag_results.append({
                "question": question,
                "ground_truth_answer": ground_truth,
                "rag_system_response": rag_response,
                "retrieved_context_used": retrieved_context,
                "source": source_page
            })
            print(f"  ✅ Item {idx+1} successfully executed through RAG pipeline.")
            
        except Exception as e:
            print(f"  ⚠️ Skipping item {idx+1} due to evaluation execution variation: {e}")

    # 5. Output a clean local report card file
    output_report = os.path.join(cur_dir, "rag_performance_report.json")
    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(rag_results, f, indent=2, ensure_ascii=False)
        
    print(f"\n🎉 Evaluation Loop Complete! Saved full answers to '{output_report}'.")
    
    # Print a quick human-readable visual summary right to the terminal panel
    print("\n=== 📝 RAG PERFORMANCE REPORT CARD SUMMARY ===")
    for idx, res in enumerate(rag_results):
        print(f"\n📌 ITEM {idx+1} ({res['source']})")
        print(f"❓ QUESTION: {res['question']}")
        print(f"🎯 GROUND TRUTH EXAM ANSWER: {res['ground_truth_answer']}")
        print(f"🤖 WHAT YOUR RAG ANSWERED  : {res['rag_system_response']}")
        print("-" * 50)

if __name__ == "__main__":
    evaluate_rag_pipeline()