# model_loader.py
import torch
import pandas as pd
from models import EdgeDecoder
import os

DEVICE = torch.device("cpu")

# Get the directory of the current script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(SCRIPT_DIR, "artifacts")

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

def get_available_drugs() -> list:
    """Get list of all available drug IDs"""
    return list(drug_to_node.keys())

def predict(drug_a: str, drug_b: str) -> float:
    if drug_a not in drug_to_node or drug_b not in drug_to_node:
        raise ValueError("Unknown drug")

    i = drug_to_node[drug_a]
    j = drug_to_node[drug_b]

    z_i = node_embeddings[i].unsqueeze(0)
    z_j = node_embeddings[j].unsqueeze(0)

    # build 2-node graph
    z = torch.cat([z_i, z_j], dim=0)
    edge_index = torch.tensor([[0], [1]])

    with torch.no_grad():
        # A → B
        logit_ab = decoder(z, edge_index)
        # B → A (swap embeddings)
        logit_ba = decoder(z.flip(0), edge_index)

        # make prediction symmetric
        logit = (logit_ab + logit_ba) / 2

    return torch.sigmoid(logit).item()

    if drug_a not in drug_to_node or drug_b not in drug_to_node:
        raise ValueError("Unknown drug")

    i = drug_to_node[drug_a]
    j = drug_to_node[drug_b]

    z_i = node_embeddings[i].unsqueeze(0)
    z_j = node_embeddings[j].unsqueeze(0)

    edge_index = torch.tensor([[0], [1]])
    z = torch.cat([z_i, z_j], dim=0)

    with torch.no_grad():
        logit = decoder(z, edge_index)

    return torch.sigmoid(logit).item()
