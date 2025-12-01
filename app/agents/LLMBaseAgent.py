from google import genai

class LLMBaseAgent:
  def __init__(self, model_name):
    self.client=genai.AsyncClient()
