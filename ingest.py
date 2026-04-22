# import specific tools from langchain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# PyPDFLoader - opens and extracts the text from the pdf
#RecursiveCharacterTextSplitter - this is the 'scissors', cuts the text into small readable chunks

#setup memory(vector store) for the texts - vector embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

#instead of OpenAI using HuggingFace
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

#import torch
#import torch.nn as nn

#loads API from a hidden file
load_dotenv()

# Load the pdf file
file_path = "Fundamentals of Database Systems .pdf ( PDFDrive ).pdf"

loader = PyPDFLoader(file_path)
pages = loader.load()
print(f"Loaded {len(pages)} pages from the file")

# setup the scissors logic
# split the 1273 pages into different chunks for the AI to read and not give 'context limit'
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 150
)

#split the pages
chunks = text_splitter.split_documents(pages)

#number of chunks after splitting
print(f"the file has been split into {len(chunks)} chunks.")

#Preview one of the chinks
print("-----FIRST CHUNK PREVIEW-----")
print(chunks[0].page_content[:200])

#vector store and embeddings
#initialize the local translator
print("Downloading the local embedding model")
embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")

#vectore store - create
print("Turning chunks into vectors. This will take a moment..")
vector_db = Chroma.from_documents(
    documents= chunks,
    embedding= embeddings,
    persist_directory= "./db"
)

print("Success! Your database textbook 'Brain' is saved in the /db folder")