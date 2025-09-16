
from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
#Load Raw PDF
Data_path="data/"
def load_and_split_documents(file_path):
    loader=DirectoryLoader(file_path,glob="**/*.pdf",loader_cls=PyPDFLoader)
    documents=loader.load()
    return documents

documents= load_and_split_documents(Data_path)
#print(f"Loaded {len(documents)} documents")

#Create Chunks
def create_chunks(documents,chunk_size=500,chunk_overlap=50):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    chunks=text_splitter.split_documents(documents)
    return chunks

text_chunks=create_chunks(documents)
#print(f"Created {len(text_chunks)} text chunks")

#Create Vector Embeddings
def get_embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    embedding_model=HuggingFaceEmbeddings(model_name=model_name)
    return embedding_model

embedding_model=get_embedding_model()

#Store Embeddings in FAISS
DB_FAISS_PATH="vectorstore/db_faiss"
db= FAISS.from_documents(text_chunks,embedding_model)
db.save_local(DB_FAISS_PATH)