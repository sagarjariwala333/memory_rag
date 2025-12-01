from fastapi import UploadFile

async def process_file(file: UploadFile):
    file_content = (await file.read()).decode("utf-8")
    print(file_content)
    return file_content