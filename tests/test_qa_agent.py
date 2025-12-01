import pytest
from app.agents.qa_agent import QAAgent
from app.services.vector_db_service import VectorDbService
from app.agents.gemini_llm import GeminiLLM

@pytest.mark.asyncio
async def test_qa_answer_returns_text(monkeypatch):
    # Mock the LLM and vector DB to avoid external calls
    async def fake_generate_embedding(self, texts):
        # Return list of objects with embedding attribute
        class MockEmbedding:
            def __init__(self, embedding):
                self.embedding = embedding
        return [MockEmbedding([0.1] * 1536)]

    async def fake_generate(self, prompt):
        return "This is a mocked answer."

    class DummyVectorDb:
        def retrieve(self, query, top_k=5):
            return {"documents": [["dummy doc"]], "ids": [["1"]]}

    monkeypatch.setattr(GeminiLLM, "generate_embedding", fake_generate_embedding)
    monkeypatch.setattr(GeminiLLM, "generate", fake_generate)
    monkeypatch.setattr(VectorDbService, "retrieve", DummyVectorDb().retrieve)
    # Also mock init of VectorDbService to avoid Chroma client creation
    monkeypatch.setattr(VectorDbService, "__init__", lambda self: None)

    agent = QAAgent()
    answer = await agent.answer("What is LangGraph?")
    assert isinstance(answer, str) and len(answer) > 0
