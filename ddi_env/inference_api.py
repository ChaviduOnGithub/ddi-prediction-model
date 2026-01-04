# inference_api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_loader import predict, get_available_drugs

app = FastAPI(title="DDI Graph Model API")

class DDIRequest(BaseModel):
    drugA: str
    drugB: str

class DDIResponse(BaseModel):
    drugA: str
    drugB: str
    probability: float
    risk: str

class DrugInfo(BaseModel):
    drugId: str
    name: str

def risk_label(p: float) -> str:
    if p < 0.3:
        return "Low"
    if p < 0.6:
        return "Medium"
    return "High"

@app.get("/drugs", response_model=list[DrugInfo])
def get_drugs():
    """Get list of all available drugs"""
    drugs = get_available_drugs()
    return [{"drugId": drug_id, "name": drug_id} for drug_id in drugs]

@app.post("/predict", response_model=DDIResponse)
def predict_ddi(req: DDIRequest):
    try:
        prob = predict(req.drugA, req.drugB)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "drugA": req.drugA,
        "drugB": req.drugB,
        "probability": round(prob, 4),
        "risk": risk_label(prob)
    }
