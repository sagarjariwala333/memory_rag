from pydantic import BaseModel

class Test(BaseModel):
  name: list[str]

class ClassifyTest(BaseModel):
  intent: str

class QARequest(BaseModel):
  question: str

from typing import Optional

class GraphState(BaseModel):
  file: Optional[str] = None
  question: str
  retrieved_docs: list[str] = []
  answer: Optional[str] = None