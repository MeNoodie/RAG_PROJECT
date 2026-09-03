import chromadb
import logfire

from backend.config import settings
from backend.services.retrieval.embeddings import embed_query


def _get_collection():
    client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIRECTORY)
    return client.get_or_create_collection(
        name=settings.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def search_enterprise_knowledge(query: str, limit: int = 8):
    """Return the most relevant stored chunks for a query."""
    try:
        response = _get_collection().query(
            query_embeddings=[embed_query(query)],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]
        return [
            {
                "content": document,
                "source": metadata.get("source", "Unknown"),
                "score": 1 - distance,
            }
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]
    except Exception as error:
        logfire.error(f"ChromaDB search failed: {error}")
        return []
