from flask import Flask, render_template, request
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
import os

from langchain_community.document_loaders import PyPDFLoader, MergedDataLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings

from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI



from langchain_community.vectorstores import FAISS

load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")

# Initialize Flask app
app = Flask(__name__)

# Load and prepare documents only once (to optimize performance)
def load_documents():
    loaders = [
        PyPDFLoader("D:/Generative.AI/LegalGPT/DATA/case-law.pdf"),
        PyPDFLoader("D:/Generative.AI/LegalGPT/DATA/GIZ_Compliance-guidence.pdf"),
        PyPDFLoader("D:/Generative.AI/LegalGPT/DATA/IPC.pdf"),
        PyPDFLoader("D:/Generative.AI/LegalGPT/DATA/Labour Act.pdf"),
        PyPDFLoader("DATA/privacy-law.pdf"),
        PyPDFLoader("DATA/rti-act.pdf"),
        PyPDFLoader("DATA/the_code_of_criminal.pdf"),
    ]
    merged_loader = MergedDataLoader(loaders)
    all_documents = merged_loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(all_documents)

    return chunks

# Create vectorstore
documents = load_documents()
embedding = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents, embedding)
retriever = vectorstore.as_retriever(search_type="similarity", k=5)

# Initialize LLM
llm = ChatOpenAI(model="gpt-4-turbo-2024-04-09")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        query = request.form["query"]
        try:
            # Translate to English
            translated_query = GoogleTranslator(source='auto', target='en').translate(query)

            # Process query with RetrievalQA
            qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
            result = qa_chain.run(translated_query)
        except Exception as e:
            result = "Something went wrong while processing your query."

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
