from app.services.vector_db_service import VectorDbService, StoreEmbedding
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.agents.gemini_llm import GeminiLLM

gemini_llm = GeminiLLM()
class DocumentAgent(VectorDbService):
    def __init__(self, document: list[str]):
        self.document = document

    async def store_document(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(self.document)
        embedding_arr = await gemini_llm.embed_documents([doc.page_content for doc in docs]).get("embedding")
        embedding_store = []
        for doc, embedding in zip(docs, embedding_arr):
            store_embedding = StoreEmbedding(
                id=doc.metadata["id"],
                embedding=embedding,
                text=doc.page_content,
                metadata=doc.metadata
            )
            embedding_store.append(store_embedding)
        self.add_document(embedding_store)
        