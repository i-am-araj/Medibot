import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
#Setup LLM(Mistral with HuggingFaceHub))
load_dotenv(dotenv_path=".env")
HF_TOKEN=os.getenv("HF_TOKEN")

huggingface_repo_id="mistralai/Mistral-7B-Instruct-v0.3"
def load_llm(model_name=huggingface_repo_id,hf_token=HF_TOKEN):
    llm = HuggingFaceEndpoint(
        repo_id=model_name,
        huggingfacehub_api_token=hf_token,   # ✅ pass HF token here
        temperature=0.5,
        max_new_tokens=512     # ✅ int, not string
    )
    chat_model=ChatHuggingFace(llm=llm)
    return chat_model

#Connect LLM with Memory(FAISS)
DB_FAISS_PATH="vectorstore/db_faiss/"
custom_prompt_template="""Use the piecies of information provided in the context to answer user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Dont provide anything outside the context.
Context: {context}
Question: {question}
Start the answer directly. No small talk please."""

def get_custom_prompt(prompt_template=custom_prompt_template):
    prompt=PromptTemplate(
        template=prompt_template,
        input_variables=["context","question"]
    )
    return prompt

#Load Database
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)

#Create Chain
qa_chain=RetrievalQA.from_chain_type(
    llm=load_llm(huggingface_repo_id),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k":3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt":get_custom_prompt(custom_prompt_template)}
)

#Invoke the chain
user_query=input("Enter your medical question here: ")
response=qa_chain.invoke({'query':user_query})
print("Result: ",response['result'])
print("Source Documents: ",response['source_documents'])