# inference_api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_loader import predict, get_available_drugs

app = FastAPI(title="DDI Graph Model API")
 # Removed smiles_image_api router

class DDIRequest(BaseModel):
    drugA: str
    drugB: str

class MolecularProperties(BaseModel):
    molecular_weight: float
    num_atoms: int
    num_bonds: int
    logp: float
    num_h_donors: int
    num_h_acceptors: int

class DDIResponse(BaseModel):
    drugA: str
    drugB: str
    probability: float
    risk: str
    embedding_similarity: float
    drug_a_properties: MolecularProperties
    drug_b_properties: MolecularProperties
    drug_a_smiles: str
    drug_b_smiles: str
    drug_a_neighbors: list[str]
    drug_b_neighbors: list[str]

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
        result = predict(req.drugA, req.drugB)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "drugA": req.drugA,
        "drugB": req.drugB,
        "probability": result["probability"],
        "risk": risk_label(result["probability"]),
        "embedding_similarity": result["embedding_similarity"],
        "drug_a_properties": result["drug_a_properties"],
        "drug_b_properties": result["drug_b_properties"],
        "drug_a_smiles": result["drug_a_smiles"],
        "drug_b_smiles": result["drug_b_smiles"],
        "drug_a_neighbors": result["drug_a_neighbors"],
        "drug_b_neighbors": result["drug_b_neighbors"]
    }
