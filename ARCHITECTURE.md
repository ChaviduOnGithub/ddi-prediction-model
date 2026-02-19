# DDI Graph Model - Architecture Diagram

## High-Level System Architecture

```mermaid
graph TB
    subgraph Data["Data Layer"]
        A["OGB DDI Dataset<br/>(ogbl-ddi)"]
        B["Drug Mappings<br/>(nodeidx2drugid)"]
        C["Raw Drug Data<br/>(drug.csv)"]
    end

    subgraph Processing["Data Processing"]
        D["Dataset Loader<br/>(PygLinkPropPredDataset)"]
        E["Edge Index Generator<br/>(Train/Valid/Test Split)"]
        F["Node Initialization<br/>(Random Embeddings)"]
    end

    subgraph Training["Training Pipeline"]
        G["GraphSAGE Encoder<br/>(GNN Architecture)"]
        H["Edge Decoder<br/>(Binary Classifier)"]
        I["Loss Function<br/>(Binary Cross-Entropy)"]
        J["Optimizer<br/>(AdamW + LR Scheduler)"]
        K["Evaluator<br/>(Hits@20 Metric)"]
    end

    subgraph Storage["Model Artifacts"]
        L["graphsage.pt<br/>(Encoder Weights)"]
        M["edge_decoder.pt<br/>(Decoder Weights)"]
        N["node_embeddings.pt<br/>(Pre-computed Embeddings)"]
        O["Drug Mapping File<br/>(CSV.GZ)"]
    end

    subgraph Inference["Inference Layer"]
        P["Model Loader<br/>(Load Pre-trained Models)"]
        Q["Predict Function<br/>(Forward Pass)"]
    end

    subgraph API["REST API"]
        R["FastAPI Application"]
        S["GET /drugs<br/>(List Available Drugs)"]
        T["POST /predict<br/>(Predict DDI)"]
    end

    subgraph Client["Client Layer"]
        U["API Client"]
        V["Web UI<br/>(Optional)"]
    end

    A --> D
    B --> F
    C --> F
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    K --> J
    J --> G

    G --> L
    H --> M
    G --> N
    B --> O

    L --> P
    M --> P
    N --> P
    O --> P
    P --> Q
    Q --> R
    R --> S
    R --> T
    S --> U
    T --> U
    U --> V

    style Data fill:#e1f5ff
    style Processing fill:#fff3e0
    style Training fill:#f3e5f5
    style Storage fill:#e8f5e9
    style Inference fill:#fce4ec
    style API fill:#f1f8e9
    style Client fill:#ede7f6
```

## System Components

### 1. **Data Layer**
- **OGB DDI Dataset**: Open Graph Benchmark link prediction dataset containing drug-drug interactions
- **Drug Mappings**: Node ID to drug ID mappings for inference
- **Raw Drug Data**: CSV files with additional drug information

### 2. **Data Processing**
- **Dataset Loader**: Loads OGB dataset using PyTorch Geometric
- **Edge Index Generator**: Creates train/validation/test edge splits with negative samples
- **Node Initialization**: Initializes random embeddings for nodes (GNN-only approach)

### 3. **Training Pipeline**
- **GraphSAGE Encoder**: Graph neural network (3 layers, 256 hidden units) that learns node representations
- **Edge Decoder**: MLP-based classifier for predicting drug-drug interactions
- **Loss Function**: Binary cross-entropy with logits for link prediction
- **Optimizer**: AdamW with learning rate scheduler (step-based decay)
- **Evaluator**: OGB evaluator using Hits@20 metric

### 4. **Model Artifacts**
- **graphsage.pt**: Serialized GraphSAGE encoder weights
- **edge_decoder.pt**: Serialized edge decoder weights
- **node_embeddings.pt**: Pre-computed node embeddings for inference
- **Drug Mapping File**: CSV mapping for node ID to drug information

### 5. **Inference Layer**
- **Model Loader**: Loads pre-trained models and embeddings from artifacts
- **Predict Function**: Executes forward pass for DDI prediction

### 6. **REST API**
- **FastAPI Application**: Web framework for serving predictions
- **GET /drugs**: Returns list of available drugs
- **POST /predict**: Predicts interaction probability between two drugs

### 7. **Client Layer**
- **API Client**: Consumes inference endpoints
- **Web UI**: Optional frontend interface (future enhancement)

## Data Flow

### Training Flow
```
OGB Dataset 
    ↓
PyTorch Geometric Loader
    ↓
Node Embeddings (Random Init)
    ↓
GraphSAGE Forward Pass
    ↓
Edge Decoder Forward Pass
    ↓
Loss Calculation
    ↓
Backpropagation & Optimization
    ↓
Validation & Evaluation
    ↓
Save Model Artifacts
```

### Inference Flow
```
Drug A & Drug B (String IDs)
    ↓
Load Pre-trained Models
    ↓
GraphSAGE Encoder (Get embeddings)
    ↓
Edge Decoder (Classify interaction)
    ↓
Sigmoid (Convert to probability 0-1)
    ↓
Risk Label (Low/Medium/High)
    ↓
JSON Response
```

## Key Technologies

| Component | Technology |
|-----------|-----------|
| Graph Neural Networks | PyTorch Geometric |
| Dataset | Open Graph Benchmark (OGB) |
| Web Framework | FastAPI |
| Deep Learning | PyTorch |
| Data Processing | NumPy, Pandas |
| Model Architecture | GraphSAGE + MLP |

## Model Architecture Details

### GraphSAGE Encoder
- **Input**: Node features (128-dim embeddings)
- **Layers**: 3 graph convolution layers
- **Hidden Dimension**: 256
- **Output**: Node embeddings (256-dim)

### Edge Decoder
- **Input**: Concatenated node embeddings (512-dim)
- **MLP Hidden Dimension**: 256
- **Dropout**: 0.3
- **Output**: Edge probability (scalar, passed through sigmoid for inference)

## Deployment Stack

```
Client Application
    ↓
HTTP/REST
    ↓
FastAPI Server (inference_api.py)
    ↓
Model Loader (model_loader.py)
    ↓
PyTorch Models (artifacts/)
    ↓
Inference Results
```

## Notes

- **GNN-Only Approach**: Current implementation uses pure graph neural networks without SMILES molecular features
- **Pre-trained Models**: Models are pre-trained and stored in `artifacts/` for quick deployment
- **Scalability**: GraphSAGE enables scalable inference on large drug networks
- **Risk Classification**: Predictions are automatically categorized into Low/Medium/High risk based on probability thresholds
