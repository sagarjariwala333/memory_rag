from .gemini_llm import GeminiLLM
from app.utility.propmt_utility import classify_system_prompt
from pydantic import BaseModel

class ClassifierAgent(GeminiLLM):

  async def classify(self, message: str, model: type[BaseModel]) -> str:
    try:
      response = await self.generate_structured(prompt=message, model=model, system_prompt=classify_system_prompt)
      return response
    except Exception as e:
      print("[Classifier Error]", e)
      return ""