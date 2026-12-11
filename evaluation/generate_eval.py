import os
import json
print("✨ Lightweight Python engine activated successfully!")

# We use pure 'pypdf' instead of LangChain loaders to completely bypass the SciPy deadlock
from pypdf import PdfReader
from langchain_ollama import OllamaLLM  # Matches your working query.py structure

def generate_evaluation_dataset(target_count=15):
    print("🚀 Initializing local evaluation dataset generator...")
    
    # Dynamically locate project root
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(cur_dir)
    source_dir = os.path.join(project_root, "data/source_docs")
    
    if not os.path.exists(source_dir) or not os.listdir(source_dir):
        # Fallback to local source_docs or legacy path
        source_dir = os.path.join(project_root, "Multi_PDF_Study_Buddy/source_docs")
        if not os.path.exists(source_dir) or not os.listdir(source_dir):
            print(f"❌ Error: 'data/source_docs' folder is empty or not found.")
            return

    print("📖 Reading PDFs directly using pypdf (bypassing heavy frameworks)...")
    pages_pool = []
    
    # Manually extract text page by page using lightweight pypdf
    for file in os.listdir(source_dir):
        if file.endswith(".pdf"):
            file_path = os.path.join(source_dir, file)
            try:
                reader = PdfReader(file_path)
                for page_idx, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text and len(text.strip()) > 400:  # Only take text-rich pages
                        pages_pool.append({
                            "text": text.strip(),
                            "source": file,
                            "page": page_idx + 1
                        })
            except Exception as e:
                print(f"  ⚠️ Skipping file {file} due to read variation: {e}")
                
    if not pages_pool:
        print("❌ Error: No text-heavy pages could be extracted from your source files.")
        return

    # Evenly sample pages across your materials (beginning, middle, end)
    step = max(1, len(pages_pool) // target_count)
    selected_pages = pages_pool[::step][:target_count]

    print("🧠 Waking up local llama3 engine...")
    llm = OllamaLLM(model="llama3", temperature=0.1)
    eval_dataset = []

    print(f"🧬 Asking Llama3 to generate {len(selected_pages)} test items locally...")
    for idx, page_data in enumerate(selected_pages):
        
        # Plain text prompt template with zero internal LangChain parser imports
        prompt = f"""You are an expert professor designing a strict verification dataset for an exam.
Analyze the following textbook/document snippet:

--- START SNIPPET ---
{page_data['text']}
--- END SNIPPET ---

Generate a single, high-quality evaluation item based strictly on the snippet above.
You MUST respond ONLY with a raw, valid JSON object matching this exact schema. Do not include any conversational introduction, markdown code blocks, or summary notes:
{{
  "question": "A deeply specific question a student would ask based strictly on the text block.",
  "ground_truth_context": "The exact literal sentence or short paragraph copied word-for-word from the text snippet that answers the question.",
  "reference_answer": "The ideal, comprehensive answer written using ONLY the provided context."
}}"""

        try:
            response_text = llm.invoke(prompt).strip()
            
            # Clean up potential markdown wrappers if llama3 accidentally wraps it in ```json
            if response_text.startswith("```"):
                lines = response_text.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                response_text = "\n".join(lines).strip()

            # Safely parse text straight into structured JSON data
            result = json.loads(response_text)
            result["source_file"] = f"{page_data['source']} (Page {page_data['page']})"
            eval_dataset.append(result)
            
            print(f"  ✅ Successfully generated exam pair {idx+1}/{len(selected_pages)} from {page_data['source']} (P. {page_data['page']})")
            
        except Exception as e:
            print(f"  ⚠️ Skipping item {idx+1} due to parsing variation: {e}")

    # Write out the static yardstick test file
    output_file = os.path.join(cur_dir, "eval_set.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(eval_dataset, f, indent=2, ensure_ascii=False)
        
    print(f"\n🎉 Success! Created '{output_file}' containing {len(eval_dataset)} test items.")

if __name__ == "__main__":
    generate_evaluation_dataset(target_count=15)