# Handling Biologics in DDI Models: Problems & Solutions

## The Core Problem
- **Small molecules** (95% of drugs): Have SMILES strings → Can use molecular fingerprints
- **Biologics** (5% of drugs): Monoclonal antibodies, proteins → NO SMILES representation
- **Examples**: Cetuximab, Trastuzumab, Bevacizumab, Infliximab

---

## Why Option 2 (Mixed SMILES + Protein Embeddings) Fails

### 1. **CONCEPTUAL PROBLEMS**

#### Problem 1a: Heterogeneous Feature Spaces
```
Small molecule: SMILES fingerprint (2048 dims, binary)
  → Represents molecular structure, functional groups, substructures
  
Biologic: Protein embedding (1280 dims, continuous)
  → Represents sequence information, folding, domains
  
Issue: These mean COMPLETELY different things
  - Fingerprint bit[512] ≠ Embedding dim[512]
  - Different scales, distributions, interpretations
  - Biologic embeddings don't capture what makes drugs interact
```

#### Problem 1b: Different DDI Mechanisms
```
Small-small DDI: CYP450 inhibition, transporter competition, metabolism
  → Molecular structure is highly relevant

Small-biologic DDI: Immune response, target competition, aggregation
  → Sequence matters, but in different ways

Biologic-biologic DDI: Epitope overlap, immune pathway interaction
  → Neither SMILES nor standard protein embeddings capture this well
```

#### Problem 1c: Network Topology Mismatch
```
In biological networks:
  - Small molecules form dense local clusters (similar CYP inhibitors, etc.)
  - Biologics form sparse clusters (few antibodies to same target)
  - Mixed graphs have highly imbalanced node neighborhoods
  
GraphSAGE learns different aggregation patterns for sparse vs. dense regions
  → Model learns spurious patterns (small molecules interact more → predict higher scores)
```

---

### 2. **TECHNICAL PROBLEMS**

#### Problem 2a: Feature Dimension Mismatch
```python
Current model expects:
  input_dim = 512 (after projection)
  all nodes: 512-dim vectors
  
With mixed embeddings:
  Small molecules: 512 dims (SMILES fingerprint)
  Biologics: 1280 dims (ProtBERT) or 1024 dims (ESM2)
  
Workaround: Pad/concatenate → 512+1280 = 1792 dims
Issue: Wasted dimensions for small molecules, overfitting risk
```

#### Problem 2b: Embedding Quality Degradation
```python
SMILES fingerprints:
  ✓ Deterministic
  ✓ Capture local/global structure
  ✓ Well-validated for DDI
  ✗ Don't capture 3D structure, kinetics, thermodynamics

Protein embeddings (ProtBERT, ESM2):
  ✓ Pre-trained on millions of sequences
  ✓ Capture evolutionary information
  ✗ Don't capture post-translational modifications
  ✗ Don't capture protein structure well (ESM3 needed)
  ✗ Trained on sequence alone, not DDI-relevant properties
```

#### Problem 2c: Gradient Flow Issues
```
During backpropagation:
  1. Gradients flow differently through SMILES vs. protein embeddings
  2. One modality may dominate (likely the larger dimension)
  3. Loss plateaus because model learns to ignore weak modality
  
Result: Model essentially uses only one modality effectively
```

---

### 3. **PRACTICAL PROBLEMS IN YOUR MODEL**

#### Problem 3a: Training Instability
```python
# Current loss function
loss = F.binary_cross_entropy_with_logits(
    torch.cat([pos_score, neg_score]),
    labels
)

# With mixed features:
# - Small molecule scores: [0.2, 0.8, 0.3, ...] (learn from well-represented features)
# - Biologic scores: [0.45, 0.55, 0.5, ...] (predictions near 0.5, less informative)
# Result: Model learns to classify based on drug type, not true DDI
```

#### Problem 3b: Evaluation Bias
```
Hits@100 metric for test set:
  - If test set has mix of small molecules + biologics
  - Model scores biologic interactions near random (0.5)
  - Small molecule scores are well-calibrated (0.1 or 0.9)
  
Result: "Good" performance may just mean good at small molecules
```

---

## SOLUTIONS (RANKED BY PRACTICALITY)

### SOLUTION 1: Separate Representations (RECOMMENDED)
```python
# Train TWO models:
Model_SmallMol: SMILES fingerprints → DDI scores (small-small, small-biologic)
Model_Biologic: Protein embeddings → DDI scores (biologic-biologic)

Advantages:
  ✓ Simple, interpretable
  ✓ Use best features for each drug type
  ✓ Each model optimized for its data
  ✓ No architectural changes needed
  
Disadvantages:
  ✗ Less data per model (fewer biologic-biologic interactions)
  ✗ Can't capture complex mixed interactions
  
When to use: If <5% of drugs are biologics (likely in your case)
```

### SOLUTION 2: Augment Biologics with Sequence-Based Features
```python
Cetuximab example:
  1. Use protein sequence from UniProt
  2. Compute MULTIPLE representations:
     - ESM2 embedding (1280D) for sequence structure
     - Binding domain features (from InterPro/Pfam)
     - Target information (EGFR for Cetuximab)
     - Therapeutic class embedding
  
  3. Combine: 1280D (ESM2) + 128D (domain features) + 64D (target) = 1472D
  4. Project back to 512D with learned projection:
     input_dim → 512D projection
  
Advantages:
  ✓ Richer representation
  ✓ Single unified model
  ✗ Only for biologics with known sequences
  ✗ More complex feature engineering
```

### SOLUTION 3: Use Pre-trained Graph Models (ADVANCED)
```python
ChemBERTa + ProtBERT:
  - Small molecules: ChemBERTa (trained on SMILES)
  - Biologics: ProtBERT (trained on sequences)
  - Both → 768D vectors (unified output dimension)
  
Fine-tune together with attention mechanism:
  - Learns which modality matters for each edge type
  - Still risky due to fundamental domain mismatch
```

### SOLUTION 4: Hybrid Approach (MOST ROBUST)
```python
Train THREE sub-models:
  1. Small-Small: SMILES fingerprints
  2. Biologic-Biologic: Protein embeddings + therapeutic class
  3. Small-Biologic: 
     - Small mol features: SMILES fingerprint
     - Biologic features: Protein + target info
     - Separate encoder for heterogeneous features
     
Ensemble predictions: Average the three models

This is what real pharmaceutical AI systems do
```

---

## IMMEDIATE FIX FOR YOUR NOTEBOOK

For missing SMILES (like Cetuximab):

### Option A: Use Therapeutic Class + Manual Features (SIMPLE)
```python
# Replace missing SMILES with therapeutic class embedding
drug_classes = {
    'EGFR_inhibitor': [1, 0, 0, 0, 0],  # One-hot
    'HER2_inhibitor': [0, 1, 0, 0, 0],
    'TNF_inhibitor': [0, 0, 1, 0, 0],
    'PD-1_inhibitor': [0, 0, 0, 1, 0],
    'CD20_antibody': [0, 0, 0, 0, 1],
}

# Fill missing node features with class embedding
if use_smiles:
    for node in missing_smiles_nodes:
        drug_class = get_drug_class(drug_ids[node])
        data.x[node] = torch.tensor(drug_classes.get(drug_class, [0]*5), dtype=torch.float)
```

### Option B: Download Sequences from UniProt (BETTER)
```python
# Use BioPython + UniProt API to fetch sequences for biologics
from Bio import SeqIO
import requests

def get_protein_embedding(drug_name):
    # Query UniProt for monoclonal antibody
    response = requests.get(f"https://rest.uniprot.org/uniprotkb/search?query={drug_name}&format=json")
    sequence = response.json()['results'][0]['sequence']['value']
    # Use ESM2 or similar to embed the sequence
    return esm2_embed(sequence)
```

### Option C: Use Target Information (PRAGMATIC)
```python
# Cetuximab → targets EGFR
# Instead of SMILES or protein sequence, use TARGET-BASED features:
drug_targets = {
    'Cetuximab': 'EGFR',
    'Trastuzumab': 'HER2',
    'Bevacizumab': 'VEGF',
}

# Get target protein embedding from UniProt
# Use that as the drug feature
```

---

## RECOMMENDATION FOR YOUR PROJECT

**Current situation**: 
- Dataset: ogbl-ddi (likely 90%+ small molecules)
- Problem: Few biologics like Cetuximab (no SMILES)

**Best approach**:
1. **Identify biologics** in your dataset
2. **For each biologic**: 
   - Fetch protein sequence from UniProt
   - Use ESM2 or ProtBERT for embedding
   - Keep separate from small molecule model OR
   - Pad/project to same dimension (512D) with learned projection
3. **Train single model** with mixed features BUT:
   - Add regularization to prevent one modality dominating
   - Monitor validation separately for small-mol vs biologic edges
   - Consider weighted loss (higher weight on biologic edges)

4. **If biologics are <5% of data**:
   - Use Solution 1 (separate models)
   - Simpler, more interpretable, better performance

---

## KEY INSIGHT

**The real problem isn't the missing SMILES—it's that biologics and small molecules have fundamentally different pharmacology:**

| Aspect | Small Molecule | Biologic |
|--------|---|---|
| **Feature importance** | Molecular structure | Protein sequence + structure |
| **DDI mechanism** | Metabolism, transporters | Immune response, epitopes |
| **Network role** | Dense local clustering | Sparse, hub-like |
| **Best representation** | SMILES fingerprint | Protein embedding + target info |
| **Model architecture** | Standard GNN | Needs heterogeneous attention |

**Mixing them in one model without care = Poor performance**

