from fastapi import FastAPI

from .model_api import router as model_router

app = FastAPI()

app.include_router(model_router)

@app.get("/")
def root():
    return {"message": "Model1 FastAPI is running."}
