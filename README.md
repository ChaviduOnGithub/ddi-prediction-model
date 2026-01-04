# Drug-Drug Interaction (DDI) Graph Model

A machine learning project for predicting drug-drug interactions using graph neural networks.

## Overview

This project implements a Graph Neural Network (GNN) based approach to predict interactions between pharmaceutical drugs. The model leverages GraphSAGE architecture with node embeddings to identify potential DDI risks.

## Features

- **Graph-based Drug Representation**: Utilizes OGB DDI dataset with drug relationships
- **GraphSAGE Model**: Advanced GNN architecture for scalable node embedding generation
- **Edge Prediction**: Binary classification for detecting drug interactions
- **REST API**: FastAPI-based inference endpoint for real-time predictions
- **Pre-trained Models**: Includes artifacts for quick deployment

## Project Structure

```
├── ddi_env/                          # Main Python environment
│   ├── main.py                       # Primary training/inference script
│   ├── main.ipynb                    # Jupyter notebook for development
│   ├── inference_api.py              # FastAPI application for predictions
│   ├── model_loader.py               # Model loading utilities
│   ├── models.py                     # Neural network model definitions
│   ├── map.py                        # Drug mapping utilities
│   ├── missing_smiles.py             # SMILES handling
│   ├── artifacts/                    # Pre-trained model weights
│   │   ├── graphsage.pt              # GraphSAGE model
│   │   ├── edge_decoder.pt           # Edge prediction decoder
│   │   └── node_embeddings.pt        # Pre-computed node embeddings
│   └── dataset/                      # Local dataset copies
│
├── dataset/                          # Raw dataset storage
│   └── ogbl_ddi/                     # OGB DDI dataset
│       ├── raw/                      # Raw data files
│       ├── processed/                # Processed PyTorch Geometric data
│       ├── split/                    # Train/val/test splits
│       └── mapping/                  # Drug ID mappings
│
└── README.md                         # This file
```

## Installation

### Prerequisites
- Python 3.8+
- PyTorch with CUDA support (optional)
- PyTorch Geometric

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Model1
   ```

2. **Create virtual environment** (if not using existing ddi_env)
   ```bash
   python -m venv ddi_env
   ddi_env\Scripts\activate  # On Windows
   source ddi_env/bin/activate  # On Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset**
   ```bash
   python -c "from ogb.linkproppred import LinkPropPredDataset; dataset = LinkPropPredDataset(name='ogbl-ddi')"
   ```

## Usage

### Training the Model

```bash
python ddi_env/main.py
```

### Running Inference API

```bash
python -m uvicorn ddi_env.inference_api:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000/docs` for interactive documentation.

### API Endpoints

#### Get Available Drugs
```
GET /drugs
```
Returns a list of all available drugs in the database.

**Response:**
```json
[
  {"drugId": "DB00001", "name": "DB00001"},
  {"drugId": "DB00002", "name": "DB00002"}
]
```

#### Predict DDI
```
POST /predict
```
Predicts the interaction probability between two drugs.

**Request:**
```json
{
  "drugA": "DB00001",
  "drugB": "DB00002"
}
```

**Response:**
```json
{
  "drugA": "DB00001",
  "drugB": "DB00002",
  "probability": 0.7523,
  "risk": "High"
}
```

Risk Levels:
- **Low**: probability < 0.3
- **Medium**: 0.3 ≤ probability < 0.6
- **High**: probability ≥ 0.6

## Model Architecture

### GraphSAGE
- Graph sampling and aggregating embeddings
- Multi-layer neighborhood aggregation
- Scalable to large graphs

### Edge Decoder
- Dot-product based edge prediction
- Binary classification for interaction presence

## Dataset

This project uses the **OGB DDI (Open Graph Benchmark - Drug-Drug Interaction)** dataset:
- **Nodes**: ~20,000 drugs
- **Edges**: ~5.1M interactions
- **Task**: Link prediction for drug-drug interactions

## Performance Metrics

Evaluated on standard metrics:
- ROC-AUC Score
- Average Precision
- Hits@K

## Development

### Branch Structure
- `main` - Production-ready code
- `develop` - Development and testing
- `feature/*` - Feature development branches
- `bugfix/*` - Bug fix branches

### Making Changes
1. Create a feature branch from `develop`
2. Make your changes and test thoroughly
3. Create a pull request for review
4. Merge to `develop` after approval
5. Periodically merge `develop` to `main` for releases

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes with clear messages
4. Push to your branch
5. Create a Pull Request

## Requirements

Key dependencies:
- torch
- torch_geometric
- fastapi
- uvicorn
- ogb
- numpy
- scipy
- scikit-learn

See `requirements.txt` for complete list.

## License

[Specify your license here - e.g., MIT, Apache 2.0]

## Contact

For questions or collaboration inquiries, please open an issue or contact the maintainers.

## Citation

If you use this project in your research, please cite:

```bibtex
@article{ogb,
  title={Open Graph Benchmark: Datasets for Open Graph Learning},
  author={Hu, Weihua and Fey, Matthias and Zitnik, Marinka and Dong, Yuxuan and Ren, Honglei and Liu, Bowen and Catasta, Michele and Leskovec, Jure},
  year={2020}
}
```

## Acknowledgments

- Built with [PyTorch](https://pytorch.org/) and [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- Dataset from [Open Graph Benchmark](https://ogb.stanford.edu/)
- API framework: [FastAPI](https://fastapi.tiangolo.com/)

---

**Last Updated**: January 2026
