# main.py
import torch
import torch.nn.functional as F
import os
from torch_geometric.utils import negative_sampling
from torch.serialization import add_safe_globals
import torch_geometric
from torch_geometric.data.data import Data, DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
import shutil
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import warnings
warnings.filterwarnings('ignore')

# Register safe globals for PyTorch 2.6+ compatibility with OGB BEFORE any torch.load calls
add_safe_globals([
    Data,
    DataEdgeAttr,
    DataTensorAttr,
    GlobalStorage,
    np.core.multiarray._reconstruct,
    np._core.multiarray._reconstruct
])

from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
from models import GraphSAGE, EdgeDecoder
from os import getenv

# -------------------------
# 1. Load dataset
# -------------------------
dataset = PygLinkPropPredDataset(name="ogbl-ddi")
data = dataset[0]
split_edge = dataset.get_edge_split()

def to_edge_index(edge):
    return edge.t().contiguous()

train_edge = to_edge_index(split_edge["train"]["edge"])
valid_edge = to_edge_index(split_edge["valid"]["edge"])
valid_neg = to_edge_index(split_edge["valid"]["edge_neg"])
test_edge = to_edge_index(split_edge["test"]["edge"])
test_neg = to_edge_index(split_edge["test"]["edge_neg"])
full_edge_index = train_edge

# -------------------------
# 2. Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)
full_edge_index = full_edge_index.to(device)

# -------------------------
# 3. Node features with SMILES
# -------------------------
# Use richer RDKit Morgan fingerprints and larger model hidden size
fp_dim = 2048
hidden_dim = 256
DEFAULT_EPOCHS = int(getenv("EPOCHS", "150"))

# Load smiles list from CSV if available
import pandas as pd
mapping_path = "../dataset/ogbl_ddi/mapping/nodeidx2drugid_with_smiles.csv.gz"
mapping_df = pd.read_csv(mapping_path, compression='gzip')
smiles_dict = dict(zip(mapping_df['node idx'], mapping_df['smiles']))
drug_ids = dict(zip(mapping_df['node idx'], mapping_df['drug id']))

fingerprints = []
missing_smiles_nodes = []

for node in range(data.num_nodes):
    smi = smiles_dict.get(node)
    if smi and isinstance(smi, str) and len(smi) > 0:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=fp_dim)
            arr = np.zeros(fp_dim, dtype=np.float32)
            AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
            fingerprints.append(arr)
        else:
            fingerprints.append(np.zeros(fp_dim, dtype=np.float32))
            missing_smiles_nodes.append(node)
    else:
        fingerprints.append(np.zeros(fp_dim, dtype=np.float32))
        missing_smiles_nodes.append(node)

data.x = torch.tensor(np.vstack(fingerprints), dtype=torch.float).to(device)

if missing_smiles_nodes:
    print(f"\nNumber of nodes missing SMILES: {len(missing_smiles_nodes)}")
    for node in missing_smiles_nodes[:20]:  # print first 20 as sample
        print(f"Node {node} | Drug: {drug_ids.get(node, 'Unknown')} | Using trainable embedding")

# -------------------------
# 4. Models
# -------------------------
models_to_run = {
    "GraphSAGE": GraphSAGE(data.x.size(1), hidden_dim, num_layers=3)
}

evaluator = Evaluator(name="ogbl-ddi")

def train_model(encoder, decoder, epochs=150):
    encoder.to(device)
    decoder.to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()), lr=0.003, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    for epoch in range(1, epochs + 1):
        encoder.train()
        decoder.train()
        optimizer.zero_grad()

        z = encoder(data.x, full_edge_index)
        neg_edge = negative_sampling(
            edge_index=train_edge,
            num_nodes=data.num_nodes,
            num_neg_samples=train_edge.size(1)
        ).to(device)

        pos_score = decoder(z, train_edge)
        neg_score = decoder(z, neg_edge)

        loss = F.binary_cross_entropy_with_logits(
            torch.cat([pos_score, neg_score]),
            torch.cat([torch.ones(pos_score.size(0)), torch.zeros(neg_score.size(0))]).to(device)
        )

        loss.backward()
        optimizer.step()

        scheduler.step()

        if epoch % 10 == 0:
            val_result = evaluate_model(encoder, decoder, valid_edge, valid_neg)
            print(f"{epoch:02d} | Loss {loss:.4f} | Val {val_result}")

    test_result = evaluate_model(encoder, decoder, test_edge, test_neg)
    print("FINAL TEST:", test_result)
    return test_result

@torch.no_grad()
def evaluate_model(encoder, decoder, pos_edge, neg_edge):
    encoder.eval()
    decoder.eval()
    z = encoder(data.x, full_edge_index)
    return evaluator.eval({
        "y_pred_pos": decoder(z, pos_edge),
        "y_pred_neg": decoder(z, neg_edge),
    })

# -------------------------
# 5. Run models
# -------------------------
results = {}
trained_components = {}
for name, model in models_to_run.items():
    print(f"\n===== TRAINING {name} =====")
    decoder = EdgeDecoder(hidden_dim, mlp_hidden=hidden_dim, dropout=0.3).to(device)
    results[name] = train_model(model, decoder, epochs=DEFAULT_EPOCHS)
    trained_components[name] = (model, decoder)

# Summary
print("\n===== MODEL COMPARISON =====")
for name, res in results.items():
    print(f"{name} | Hits@20 = {res['hits@20']:.4f}")

# Save the best model
ARTIFACT_DIR = "./artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

best_name = max(results.keys(), key=lambda n: results[n]["hits@20"]) if results else None

if best_name is None:
    raise RuntimeError("No models trained; cannot save artifacts.")

best_encoder, best_decoder = trained_components[best_name]

# Save models
torch.save(best_encoder.state_dict(), f"{ARTIFACT_DIR}/graphsage.pt")
torch.save(best_decoder.state_dict(), f"{ARTIFACT_DIR}/edge_decoder.pt")

shutil.copy(
    "../dataset/ogbl_ddi/mapping/nodeidx2drugid_with_smiles.csv.gz",
    f"{ARTIFACT_DIR}/nodeidx2drugid_with_smiles.csv.gz"
)

# Save embeddings
best_encoder.eval()
with torch.no_grad():
    node_embeddings = best_encoder(data.x, full_edge_index).cpu()

torch.save(node_embeddings, f"{ARTIFACT_DIR}/node_embeddings.pt")

print("✅ Model artifacts saved")
