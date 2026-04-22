from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

#ollama libraries
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA

#same model as specified in the ingest code used here
embeddings = HuggingFaceEmbeddings(
    model_kwargs = {'device': 'cpu'}, 
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

#vault - db folder
vector_db = Chroma(
    persist_directory= "./db",
    embedding_function= embeddings
)

#search logic - talk to the databse
#query = "What is a primary key?"
# it finds 'k' (3) most similar chunks in the textbook
#docs = vector_db.similarity_search(query, k=3)
#k=3, nearest neighbour search -knn logic

#display what AI found
#print("\n-----FOUND IN TETBOOK-----")

#loop through 3 results to see them clearly
#for doc in docs:
#    print("\nCHUNK START:")
#    print(doc.page_content[:300])
#    print("-" * 30)

#initialize the LLM
llm = OllamaLLM(model = "llama3")

#creating the chain
#tells the AI: look at the vector_db first then answer based ONLY on that
#qa_chain = RetrievalQA.from_chain_type(
#    llm = llm,
#    chain_type = "stuff",
#    retriever = vector_db.as_retriever()
#)

# ask question and get human like answer
#print("\n AI is reading the textbook to answer your question..")
#response = qa_chain.invoke(query)

#print("\n----FINAL ANSWER FROM YOUR TEXTBOOK ----")
#print(response["result"])

#Create the 'Chain' that links the textbook (vector_db) to the AI (llm)
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type = "stuff",
    retriever = vector_db.as_retriever()
)

print("\n Texbokk AI is ready! Type 'exit' to stop.")

while True:
    # Capture the question fro the terminal
    user_question = input("\ Ask a question: ")

    # check if user wants to quit
    if user_question.lower() == 'exit':
        print("Goodbye!")
        break
    print("AI is searching the textbook and thinking...")

    #Process the question

    response = qa_chain.invoke(user_question)

    #show the final answer
    print("\n ----ANSWER----")
    print(response["result"])
    print("------------")