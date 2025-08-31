from config import mongo_collection, pinecone_index
from langchain.embeddings import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def retrieve_research(query, top_k=3):
    """
    Retrieve papers relevant to a query using Pinecone + MongoDB.
    """
    query_embedding = embedder.embed_query(query)
    results = pinecone_index.query(query_embedding, top_k=top_k, include_metadata=True)

    papers = []
    for match in results["matches"]:
        paper_id = match["id"]
        metadata = mongo_collection.find_one({"_id": paper_id}, {"_id": 0})
        papers.append({
            "score": match["score"],
            "metadata": metadata
        })
    return papers

if __name__ == "__main__":
    query = "Graph Neural Networks for Chemistry"
    results = retrieve_research(query)
    for r in results:
        print(r)
