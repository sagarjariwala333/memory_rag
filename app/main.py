from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from app.api.routes import router
def create_app():
  app = FastAPI(
    title="RAG multi agent",
    version="1.0.0"
  )
  app.include_router(router, prefix="/api")
  return app;

app=create_app()