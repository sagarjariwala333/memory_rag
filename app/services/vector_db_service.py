import chromadb
from typing import Optional
from pydantic import BaseModel
from chromadb.utils import embedding_functions
import os

class StoreEmbedding(BaseModel):
    id: int
    embedding: list[float]
    text: str
    metadata: Optional[dict] = None

ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"), 
    model_name=os.getenv("OPENAI_EMBEDDING_MODEL")
)

class VectorDbService:
    def __init__(self, collection_name: str = "docs"):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient()
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_document(self, document: list[StoreEmbedding]):
        self.collection.add(
            metadatas=[doc.metadata for doc in document],
            ids=[str(doc.id) for doc in document],
            documents=[doc.text for doc in document],
            embeddings=[doc.embedding for doc in document]
        )

    def retrieve(self, query: list[float], top_k: int = 5):
        return self.collection.query(
            query_embeddings=[query],
            n_results=top_k
        )