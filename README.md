## Podcast Insight Assistant
This is an advanced Retrieval Augmented Generation (RAG) system designed to solve the "Lost Context" problem common in standard semantic search.

In traditional RAG, splitting a long audio transcript into small chunks often destroys the context. A chunk like "It’s entirely possible" becomes meaningless on its own. If a user asks, "What did the guest say about physics?", a standard retriever might miss this chunk because it lacks the keywords "physics" or the speaker's name.

The Solution: Contextual Retrieval

Contextualization: Before indexing, an LLM processes every single chunk along with the full transcript to generate a succinct context line.
Hybrid Pipeline: These enriched chunks are embedded and stored.

Reranking: During retrieval, a Reranker model sorts the results to ensure high precision.

This approach significantly improves retrieval accuracy for unstructured conversation data like podcasts, interviews, and meetings.

### Tech Stack

* LLM: Google Gemini 1.5 Flash 

* Embeddings: Google text-embedding-004 

* Vector Database: ChromaDB 

* Reranking: Cohere Rerank v3 

* Orchestration & Data: Pandas, Pyarrow, Pydantic, Tenacity, Langchain