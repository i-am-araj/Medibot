import os
from dotenv import load_dotenv
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS

load_dotenv(dotenv_path=".env")
HF_TOKEN=os.getenv("HF_TOKEN")


DB_FAISS_PATH="vectorstore/db_faiss/"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)
    return db

def get_custom_prompt(prompt_template):
    prompt=PromptTemplate(
        template=prompt_template,
        input_variables=["context","question"]
    )
    return prompt

def load_llm(model_name,hf_token):
    llm = HuggingFaceEndpoint(
        repo_id=model_name,
        huggingfacehub_api_token=hf_token,   # ✅ pass HF token here
        temperature=0.5,
        max_new_tokens=512     # ✅ int, not string
    )
    chat_model=ChatHuggingFace(llm=llm)
    return chat_model

def main():
    st.title("MediBot - Your Medical Assistant")
    st.write("Ask me anything about medical topics!")

    if 'messages' not in st.session_state:
        st.session_state.messages=[]
    
    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    prompt=st.chat_input("Pass your prompt here")
    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role":"user","content":prompt})

        custom_prompt_template="""Use the piecies of information provided in the context to answer user's question.
                                If you don't know the answer, just say that you don't know, don't try to make up an answer.
                                Dont provide anything outside the context.
                                Context: {context}
                                Question: {question}
                                Start the answer directly. No small talk please."""
        HUGGINGFACE_REPO_ID="mistralai/Mistral-7B-Instruct-v0.3"
        llm=load_llm(model_name=HUGGINGFACE_REPO_ID,hf_token=HF_TOKEN)
        try:
            vectorstore=get_vectorstore()
            if vectorstore is None:
                st.error("Vectorstore could not be loaded. Please check the path and try again.")
            qa_chain=RetrievalQA.from_chain_type(
                        llm=load_llm(model_name=HUGGINGFACE_REPO_ID,hf_token=HF_TOKEN),
                        chain_type="stuff",
                        retriever=vectorstore.as_retriever(search_kwargs={"k":3}),
                        return_source_documents=True,
                        chain_type_kwargs={"prompt":get_custom_prompt(custom_prompt_template)}
                        )
            response=qa_chain.invoke({'query':prompt})
            result=response['result']
            source_docs=response['source_documents']
            result_to_display=result+"\n"+"Source Documents:\n"+str(source_docs)

            #response="Hi there! I'm MediBot. How can I assist you with your medical questions today?"
            st.chat_message("assistant").markdown(result_to_display)
            st.session_state.messages.append({"role":"assistant","content":response})
        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__=="__main__":
    main()