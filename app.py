from deep_translator import GoogleTranslator
import streamlit as st
from chain import qa_chain
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate


from langchain.chains import RetrievalQA


from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model = "gpt-4o-2024-08-06")


from dotenv import load_dotenv
import os
openai_key = os.getenv("OPENAI_API_KEY")



from langchain_community.document_loaders import PyPDFLoader, MergedDataLoader

loaders = [
    PyPDFLoader("D:\Generative.AI\LegalGPT\DATA\case-law.pdf"),
    PyPDFLoader("D:\Generative.AI\LegalGPT\DATA\GIZ_Compliance-guidence.pdf"),
    PyPDFLoader("D:\Generative.AI\LegalGPT\DATA\IPC.pdf"),
    PyPDFLoader("D:\Generative.AI\LegalGPT\DATA\Labour Act.pdf"),
    PyPDFLoader("DATA/privacy-law.pdf"),
    PyPDFLoader("DATA\\rti-act.pdf"),
    PyPDFLoader("DATA\\the_code_of_criminal.pdf"),
]

# Merge all loaders
merged_loader = MergedDataLoader(loaders)
all_documents = merged_loader.load()



splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(all_documents)


embedding = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embedding)

retriever = vectorstore.as_retriever(search_type="similarity", k=5)


query = st.text_input("Type your legal query (Hindi or English):")

if query:
    try:
        query = GoogleTranslator(source='auto', target='en').translate(query)
    except Exception as e:
        st.error("Translation failed!")


    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    result = qa_chain.run(query)

    st.success(result)

  