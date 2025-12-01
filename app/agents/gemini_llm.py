import os
# from langchain.chat_models import init_chat_model
from openai import AsyncOpenAI
from pydantic import BaseModel
from pydantic import ValidationError
import json

class GeminiLLM:
  def __init__(self, model=os.getenv("LLM_MODEL"), embedding_model=os.getenv("EMBEDDING_MODEL")):
    self.client = AsyncOpenAI(
      api_key=os.getenv("OPENAI_API_KEY"),
      base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
      )
    self.model = model
    self.embedding_model = embedding_model
  async def generate(self, prompt: str) -> str:
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content
        except Exception as e:
            print("[Gemini Error]", e)
            return ""

  async def generate_structured(self, prompt: str,
   model: type[BaseModel],
   system_prompt: str = "You are a helpful assistant.") -> BaseModel:
    try:
      schema_dict = model.model_json_schema()
      schema = {
        "name": model.__name__,
        "schema": schema_dict
      }
      response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                  {"role": "user", "content": prompt},
                  {"role": "system", "content": system_prompt}
                ],
                response_format={"type": "json_schema", "json_schema": schema}
            )
      raw = response.choices[0].message.content
      data = json.loads(raw)
      return model(**data)

    except ValidationError as ve:
            print("[Pydantic Validation Error]", ve)
            return None

    except Exception as e:
      print("[Gemini Error]", e)
      return ""

  async def generate_embedding(self, text_arr:list[str]) -> list[list[float]]:
    try:
      response = await self.client.embeddings.create(
        model=self.embedding_model,
        input=text_arr
      )
      return response.data
    except Exception as e:
      print("[Gemini Error]", e)
      return ""