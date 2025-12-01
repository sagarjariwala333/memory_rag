from langgraph.graph import StateGraph, END
from app.models.schema import GraphState
from app.services.vector_db_service import VectorDbService
from app.agents.gemini_llm import GeminiLLM

async def retrieve(state: GraphState):
    question = state.question
    llm = GeminiLLM()
    vector_db = VectorDbService()
    
    # Generate embedding
    # generate_embedding returns a list of Embedding objects (from OpenAI client)
    embedding_response = await llm.generate_embedding([question])
    
    if not embedding_response:
        return {"retrieved_docs": []}

    query_embedding = embedding_response[0].embedding
    
    # Retrieve docs
    # retrieve returns a dictionary with 'documents', 'ids', etc.
    results = vector_db.retrieve(query_embedding)
    
    # Chroma query results['documents'] is a list of lists (one list per query embedding)
    retrieved_docs = results["documents"][0] if results["documents"] else []
    
    return {"retrieved_docs": retrieved_docs}

async def answer(state: GraphState):
    question = state.question
    docs = state.retrieved_docs
    llm = GeminiLLM()
    
    context = "\n\n".join(docs)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    
    response = await llm.generate(prompt)
    
    return {"answer": response}

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("answer", answer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "answer")
workflow.add_edge("answer", END)

graph = workflow.compile()
