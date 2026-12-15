import os
import sys
from langchain.prompts import PromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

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
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

def get_qa_chain():
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL)
    
    print(f"🗄️ Connecting to local vector store at '{VECTOR_STORE_DIR}'...")
    if not os.path.exists(VECTOR_STORE_DIR):
            print(f"❌ Error: Vector store '{VECTOR_STORE_DIR}' does not exist.")
            print("Please run 'python src/ingest.py' first to index your documents.")
            return None
    
    vector_db = Chroma(
            persist_directory=VECTOR_STORE_DIR,
            embedding_function=embeddings
        )
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    #retriever = vector_db.as_retriever(search_type = "similarity_score_threshold", search_kwargs = {"score_threshold": 0.50})

    # 1. Grab all the rasw text from the database
    all_docs = vector_db.get(include=["documents", "metadatas"])

    if not all_docs["documents"]:
        print("❌ Error: Vector store is empty.")
        print("Please run 'python src/ingest.py' first to index your documents.")
        return None

    #2. Build the keyword searcher (BM25)
    bm25_retriever = BM25Retriever.from_texts(all_docs["documents"], metadatas=all_docs["metadatas"])
    bm25_retriever.k = 3

    # 3. Combine them - 50% menaing, 50% exact words
    ensemble_retriever = EnsembleRetriever(retrievers=[bm25_retriever, retriever], weights=[0.5,0.5])
    
    print(f"🧠 Initializing Ollama LLM ({OLLAMA_LLM_MODEL})...")
    llm = OllamaLLM(model=OLLAMA_LLM_MODEL, temperature=0.2)
    
    # Conversational memory buffer for multi-turn dialogue
    memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
    custom_prompt = PromptTemplate(
        template="""You are a friendly and helpful AI Study Buddy.
You have been provided with some context from the student's PDFs. 
CRITICAL RULES:
1. If the context is relevant to the user's question, use it to answer accurately.
2. If the context is completely irrelevant to the user's question, IGNORE THE CONTEXT ENTIRELY. Do not force the context into your answer. Just answer the user's question normally using your own general knowledge.
3. Keep your responses short, concise, and natural.
Context: {context}
Question: {question}
Helpful Answer:""",
input_variables=["context", "question"]
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=ensemble_retriever,
            memory=memory,
            combine_docs_chain_kwargs = {"prompt": custom_prompt},
            return_source_documents=True,
            verbose=False
        )
    return qa_chain


def start_chat_session():
    #1. Grab the brain
    qa_chain = get_qa_chain()
    if qa_chain is None:
        return

    #2. Start the loop
    while True:
        #3. User input
        user_question = input("\nYou")

        #4. Exit from the loop
        if user_question == "exit":
            break

        #5. Ask the brain and print the answer
        print("🤖 Study Buddy is thinking...")
        result = qa_chain.invoke({"question": user_question})

        print("\n💡 Study Buddy:")
        print(result["answer"])