# Multi-Agent Research Assistant

Objective:
Developed a multi-agent system that integrates ScholarAI MCP with MongoDB Atlas (metadata) and Pinecone (vector DB) to enable dynamic retrieval and retrieval-augmented generation (RAG) from sources like arXiv and PubMed. Designed multi-agent workflows using LangChain and LangGraph for automated ingestion, citation verification, and summarization, enhancing research efficiency.

Key Features:
- Ingestion of research papers with metadata in MongoDB and semantic embeddings in Pinecone.
- Retrieval of relevant research using vector similarity search.
- Multi-agent workflow with LangChain and LangGraph for:
  • Research retrieval
  • Automated summarization
  • Citation verification
- Extensible to arXiv and PubMed ingestion.
