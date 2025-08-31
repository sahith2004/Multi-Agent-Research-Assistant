from fastapi import FastAPI, Body
# from langchain.llms import LLModel
import langchain
import os
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Pinecone
from langchain_community.embeddings import BedrockEmbeddings
from langchain.llms.bedrock import Bedrock
from langchain.chains.question_answering import load_qa_chain
from langchain_community.document_loaders import DirectoryLoader
import boto3
from pinecone import Pinecone as PineconeClient
app = FastAPI()
from pinecone import Pinecone as PineconeClient
app = FastAPI()

# Set Pinecone API key and index name environment variables
os.environ["PINECONE_API_KEY"] = "c4355e08-39f3-486d-9ac6-67d0b046b08e"
# Set Pinecone API key and index name environment variables
os.environ["PINECONE_API_KEY"] = "c4355e08-39f3-486d-9ac6-67d0b046b08e"
os.environ["PINECONE_INDEX_NAME"] = "quickstart"
bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=bedrock)
loader = DirectoryLoader('mirae_text')
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.split_documents(documents)
len(docs)
# Retrieve answers function

docsearch = PineconeVectorStore.from_documents(docs, bedrock_embeddings, index_name="quickstart")






