# model_loader.py
import torch
import pandas as pd
from models import EdgeDecoder
import os
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import numpy as np

DEVICE = torch.device("cpu")

# Get the directory of the current script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(SCRIPT_DIR, "artifacts_latest")

# Load embeddings
node_embeddings = torch.load(
    f"{ARTIFACT_DIR}/node_embeddings.pt",
    map_location=DEVICE
)
node_embeddings.requires_grad_(False)

hidden_dim = node_embeddings.shape[1]

# Load decoder
decoder = EdgeDecoder(hidden_dim)
decoder.load_state_dict(
    torch.load(f"{ARTIFACT_DIR}/edge_decoder.pt", map_location=DEVICE)
)
decoder.eval()

# Load mapping
df = pd.read_csv(
    f"{ARTIFACT_DIR}/nodeidx2drugid_with_smiles.csv.gz",
    compression="gzip"
)

drug_to_node = dict(zip(df["drug id"], df["node idx"]))
node_to_drug = dict(zip(df["node idx"], df["drug id"]))
smiles_dict = dict(zip(df["drug id"], df["smiles"]))

def get_available_drugs() -> list:
    """Get list of all available drug IDs"""
    return list(drug_to_node.keys())

def _extract_molecular_properties(smiles: str) -> dict:
    """Extract molecular properties from SMILES"""
    if not smiles or not isinstance(smiles, str):
        print(f"[DEBUG] No SMILES provided or not a string: {smiles}")
        return {
            "molecular_weight": 0,
            "num_atoms": 0,
            "num_bonds": 0,
            "logp": 0,
            "num_h_donors": 0,
            "num_h_acceptors": 0
        }
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[DEBUG] RDKit failed to parse SMILES: {smiles}")
            return {
                "molecular_weight": 0,
                "num_atoms": 0,
                "num_bonds": 0,
                "logp": 0,
                "num_h_donors": 0,
                "num_h_acceptors": 0
            }
        print(f"[DEBUG] RDKit parsed SMILES: {smiles}")
        return {
            "molecular_weight": round(Descriptors.MolWt(mol), 2),
            "num_atoms": mol.GetNumAtoms(),
            "num_bonds": mol.GetNumBonds(),
            "logp": round(Descriptors.MolLogP(mol), 2),
            "num_h_donors": Descriptors.NumHDonors(mol),
            "num_h_acceptors": Descriptors.NumHAcceptors(mol)
        }
    except Exception as e:
        print(f"[DEBUG] Exception in RDKit property extraction for SMILES {smiles}: {e}")
        return {
            "molecular_weight": 0,
            "num_atoms": 0,
            "num_bonds": 0,
            "logp": 0,
            "num_h_donors": 0,
            "num_h_acceptors": 0
        }

def _calculate_embedding_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> float:
    """Calculate cosine similarity between two embeddings"""
    emb_a_norm = torch.nn.functional.normalize(emb_a, p=2, dim=-1)
    emb_b_norm = torch.nn.functional.normalize(emb_b, p=2, dim=-1)
    similarity = torch.cosine_similarity(emb_a_norm, emb_b_norm, dim=-1)
    return round(similarity.item(), 4)

def _get_neighbors(node_idx, edge_index):
    # edge_index: shape [2, num_edges]
    src, dst = edge_index
    neighbors = set(dst[src == node_idx].tolist())
    neighbors.update(src[dst == node_idx].tolist())
    return list(neighbors)

def _safe_smiles(val):
    if not isinstance(val, str):
        return ""
    if val.lower() == "nan":
        return ""
    return val

def predict(drug_a: str, drug_b: str) -> dict:
    """Predict DDI and return detailed information, including SMILES and neighbors"""
    if drug_a not in drug_to_node or drug_b not in drug_to_node:
        raise ValueError("Unknown drug")

    # Load edge index for neighbors (from processed data)
    # Use train_edge if available, else fallback to all edges
    try:
        import torch_geometric
        from ogb.linkproppred import PygLinkPropPredDataset
        dataset = PygLinkPropPredDataset(name="ogbl-ddi")
        data = dataset[0]
        edge_index = data.edge_index.cpu()
    except Exception as e:
        print(f"[DEBUG] Could not load edge_index for neighbors: {e}")
        edge_index = None

    i = drug_to_node[drug_a]
    j = drug_to_node[drug_b]

    z_i = node_embeddings[i].unsqueeze(0)
    z_j = node_embeddings[j].unsqueeze(0)

    print(f"[DEBUG] DrugA: {drug_a}, DrugB: {drug_b}")
    print(f"[DEBUG] SMILES DrugA: {smiles_dict.get(drug_a, None)}")
    print(f"[DEBUG] SMILES DrugB: {smiles_dict.get(drug_b, None)}")
    print(f"[DEBUG] Embedding DrugA: {z_i}")
    print(f"[DEBUG] Embedding DrugB: {z_j}")

    # build 2-node graph
    z = torch.cat([z_i, z_j], dim=0)
    edge_pred = torch.tensor([[0], [1]])

    with torch.no_grad():
        # A → B
        logit_ab = decoder(z, edge_pred)
        # B → A (swap embeddings)
        logit_ba = decoder(z.flip(0), edge_pred)

        # make prediction symmetric
        logit = (logit_ab + logit_ba) / 2

    probability = torch.sigmoid(logit).item()
    print(f"[DEBUG] Raw probability: {probability}")

    # Calculate embedding similarity
    emb_similarity = _calculate_embedding_similarity(z_i, z_j)
    print(f"[DEBUG] Embedding similarity: {emb_similarity}")

    # Extract molecular properties
    smiles_a = _safe_smiles(smiles_dict.get(drug_a, ""))
    smiles_b = _safe_smiles(smiles_dict.get(drug_b, ""))
    props_a = _extract_molecular_properties(smiles_a)
    props_b = _extract_molecular_properties(smiles_b)

    # Get neighbors if possible
    neighbors_a = []
    neighbors_b = []
    if edge_index is not None:
        neighbors_a = _get_neighbors(i, edge_index)
        neighbors_b = _get_neighbors(j, edge_index)
        # Convert node idx to drug id
        neighbors_a = [node_to_drug.get(idx, str(idx)) for idx in neighbors_a]
        neighbors_b = [node_to_drug.get(idx, str(idx)) for idx in neighbors_b]

    print(f"[DEBUG] Final DrugA SMILES: {smiles_a}")
    print(f"[DEBUG] Final DrugB SMILES: {smiles_b}")
    print(f"[DEBUG] DrugA neighbors: {neighbors_a}")
    print(f"[DEBUG] DrugB neighbors: {neighbors_b}")

    return {
        "probability": round(probability, 4),
        "embedding_similarity": emb_similarity,
        "drug_a_properties": props_a,
        "drug_b_properties": props_b,
        "drug_a_smiles": smiles_a,
        "drug_b_smiles": smiles_b,
        "drug_a_neighbors": neighbors_a,
        "drug_b_neighbors": neighbors_b
    }
