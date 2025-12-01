from fastapi import APIRouter
from app.utility.response_utility import success_response
from app.agents.gemini_llm import GeminiLLM
from app.models.schema import Test
from app.agents.classifier_agent import ClassifierAgent
from app.models.schema import ClassifyTest
from app.models.schema import QARequest
from app.agents.qa_agent import QAAgent
from app.services.vector_db_service import VectorDbService, StoreEmbedding
from app.utility.file_utility import process_file
from fastapi import UploadFile

router = APIRouter()
llm = GeminiLLM()
classifier = ClassifierAgent()
vector_db = VectorDbService()

@router.get("/health")
def health_check():
  return success_response({ "status": "Healthy" }, "Success")

@router.get("/llm/health")
async def call_llm():
  res = await llm.generate("Hello")
  return success_response({ "response": res }, "Success")

@router.get("/llm/health/structured")
async def call_structured_llm():
  res = await llm.generate_structured("Give me 5 examples of git version", Test)
  return success_response({ "response": res }, "Success")

@router.get("/llm/health/embedding")
async def call_embedding_llm():
  res = await llm.generate_embedding(["Hello", "World"])
  return success_response({ "response": res }, "Success")

@router.get("/llm/health/classifier")
async def call_classifier():
  res = await classifier.classify("Hello", ClassifyTest)
  return success_response({ "response": res }, "Success") 

@router.get("/llm/health/vector_db")
async def call_vector_db():
  text = ["I am good", "I am bad", "What about you?"]
  res1 = await llm.generate_embedding(text)

  store_embedding_obj_list = []

  for i, txt in enumerate(text):
    store_embedding_obj = StoreEmbedding(id=i, embedding=res1[i].embedding, text=txt)
    store_embedding_obj_list.append(store_embedding_obj)
    
  v1_res = vector_db.add_document(store_embedding_obj_list)

  res2 = await llm.generate_embedding(["How are you?"])
  v2_res = vector_db.retrieve(res2[0].embedding)
  return success_response({ "response": v2_res }, "Success")

@router.post("/upload")
async def upload_file(file: UploadFile):
  file_content = await process_file(file)
  return success_response({ "response": file_content }, "Success")

@router.post("/qa")
async def qa_endpoint(request: QARequest):
  agent = QAAgent()
  answer = await agent.answer(request.question)
  return success_response({ "answer": answer }, "Success")