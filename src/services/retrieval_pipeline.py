import sys
from pathlib import Path
import logging
import cohere
from typing import List, Dict, Any

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.storage.vector_store import VectorStoreService
from config.settings import settings

logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(self):
        self.vector_store = VectorStoreService(reset=False)
        self.cohere_client = cohere.Client(api_key=settings.COHERE_API_KEY)
        logger.info("RAG Engine initialized.")

        """
        Executes the Reranked Retrieval Pipeline:
        1. Retrieval: Fetch Top-150 via Vector Search.
        2. Reranking: Filter to Top-K via Cohere.
        """
    def search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:

        logger.info(f"Processing query: {query}")
        
        # Vector Retrieval
        try:
            search_results = self.vector_store.query(query, n_results=150)
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

        if not search_results['documents'] or not search_results['documents'][0]:
            logger.warning("No documents found in vector store.")
            return []

        # Flatten ChromaDB results
        docs = search_results['documents'][0]
        ids = search_results['ids'][0]
        metadatas = search_results['metadatas'][0]

        # Reranking
        logger.info(f"Reranking {len(docs)} candidates...")
        try:
            rerank_response = self.cohere_client.rerank(
                model=settings.RERANK_MODEL,
                query=query,
                documents=docs, # Pass combined text to reranker
                top_n=top_k,
                return_documents=False
            )
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return []

        # Format Results
        final_results = []
        for result in rerank_response.results:
            idx = result.index
            meta = metadatas[idx]
            
            final_results.append({
                "score": result.relevance_score,
                "chunk_id": ids[idx],
                "original_text": meta.get("original_text", ""),
                "context": meta.get("context", ""),
                "source_guest": meta.get("source_guest", "Unknown"),
                "source_title": meta.get("source_title", "Unknown")
            })
            
        return final_results