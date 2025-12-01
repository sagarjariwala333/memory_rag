from app.graph.qa_graph import graph

class QAAgent:
    async def answer(self, question: str) -> str:
        inputs = {"question": question}
        result = await graph.ainvoke(inputs)
        return result.get("answer", "No answer generated.")
