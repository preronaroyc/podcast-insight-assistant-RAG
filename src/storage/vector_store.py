import logging
import chromadb
import chromadb.errors
import sys
from pathlib import Path
import google.generativeai as genai
from typing import List, Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.domain.models import ContextualizedChunk
from config.settings import settings

logger = logging.getLogger(__name__)

class GeminiEmbeddingFunction(chromadb.EmbeddingFunction):
    # Custom embedding function for ChromaDB using Gemini
    def __init__(self):
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model_name = settings.EMBEDDING_MODEL

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
    def __call__(self, input: List[str]) -> List[List[float]]:
        # Google API supports batching, but we handle safety here
        # Task type 'retrieval_document' is crucial for storage
        result = genai.embed_content(
            model=self.model_name,
            content=input,
            task_type="retrieval_document"
        )
        # Handle API response structure variations
        if 'embedding' in result:
            return [result['embedding']]
        return result['embeddings']

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
    # Embeds a query using the specific query task type
    def embed_query(self, text: str) -> List[float]:
        
        result = genai.embed_content(
            model=self.model_name,
            content=text,
            task_type="retrieval_query"
        )
        return result['embedding']

class VectorStoreService:
    def __init__(self, reset: bool = False):
        self.client = chromadb.PersistentClient(path=str(settings.VECTOR_DB_PATH))
        self.ef = GeminiEmbeddingFunction()
        
        if reset:
            try:
                self.client.delete_collection("podcast_chunks")
                logger.warning("Deleted existing collection 'podcast_chunks'")
            except (ValueError, chromadb.errors.NotFoundError): 
                pass 
            except Exception as e:
                logger.warning(f"Could not delete collection: {e}")

        self.collection = self.client.get_or_create_collection(
            name="podcast_chunks",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"} # Optimize for cosine similarity
        )
        logger.info(f"VectorStore initialized at {settings.VECTOR_DB_PATH}")

    def upsert_chunks(self, chunks: List[ContextualizedChunk]) -> None:
        if not chunks:
            return
            
        try:
            self.collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.combined_text for c in chunks],
                metadatas=[c.metadata for c in chunks]
            )
            logger.info(f"Upserted {len(chunks)} chunks.")
        except Exception as e:
            logger.error(f"Failed to upsert chunks: {e}")
            raise
    # Performs semantic search
    def query(self, query_text: str, n_results: int = 150) -> Dict[str, Any]:
        
        query_vec = self.ef.embed_query(query_text)
        
        return self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results
        )