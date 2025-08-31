from config import mongo_collection, pinecone_index
from langchain.embeddings import HuggingFaceEmbeddings
import uuid

# Initialize embeddings
embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def ingest_paper(metadata, content):
    """
    Store metadata in MongoDB and embeddings in Pinecone.
    """
    # Save metadata
    paper_id = str(uuid.uuid4())
    metadata["_id"] = paper_id
    mongo_collection.insert_one(metadata)

    # Vectorize content
    embedding = embedder.embed_query(content)
    pinecone_index.upsert([(paper_id, embedding, {"title": metadata.get("title")})])

    print(f"Paper {metadata.get('title')} ingested successfully with ID {paper_id}")
    return paper_id

# Example usage (mock ingestion)
if __name__ == "__main__":
    metadata = {
        "title": "Sample arXiv Paper",
        "source": "arXiv",
        "authors": ["John Doe"],
        "year": 2024
    }
    content = "This is the abstract of a sample research paper from arXiv."
    ingest_paper(metadata, content)
