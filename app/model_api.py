import nbformat
from fastapi import APIRouter

router = APIRouter()

@router.get("/model-info")
def get_model_info():
    # Load notebook metadata
    nb = nbformat.read("../main-colab.ipynb", as_version=4)
    return {"notebook_title": nb['metadata'].get('title', 'main-colab.ipynb')}

# Add more endpoints for inference as needed
