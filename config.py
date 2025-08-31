import os
from dotenv import load_dotenv
from pymongo import MongoClient
import pinecone

# Load environment variables
load_dotenv()

# MongoDB Atlas
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB", "research_assistant")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "papers")

mongo_client = MongoClient(MONGO_URI)
mongo_db = mongo_client[MONGO_DB]
mongo_collection = mongo_db[MONGO_COLLECTION]

# Pinecone
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_env = os.getenv("PINECONE_ENVIRONMENT", "us-east-1-aws")
pinecone.init(api_key=pinecone_api_key, environment=pinecone_env)

pinecone_index_name = os.getenv("PINECONE_INDEX", "research-papers")
if pinecone_index_name not in pinecone.list_indexes():
    pinecone.create_index(pinecone_index_name, dimension=768, metric="cosine")
pinecone_index = pinecone.Index(pinecone_index_name)

# ScholarAI MCP (stub for external API)
SCHOLARAI_API_KEY = os.getenv("SCHOLARAI_API_KEY")
