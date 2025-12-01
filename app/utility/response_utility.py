from typing import Any

def success_response(data: Any, message: str = "Success"):
  return {
    "status": "success",
    "message": message,
    "data": data
  }

def error_response(error: Any, message: str = "Error"):
  return {
    "status": "error",
    "message": message,
    "error": error
  }