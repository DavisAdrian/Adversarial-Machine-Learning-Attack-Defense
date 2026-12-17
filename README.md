# Adversarial ML Defense

A comprehensive framework for studying adversarial attacks and defenses in machine learning.

## Project Structure

```
adversarial-ml-defense/
├── src/
│   ├── models/          # Neural network architectures
│   ├── attacks/         # Adversarial attack implementations
│   ├── defenses/        # Defense mechanisms
│   ├── utils/           # Data loading, metrics, visualization
│   └── api/             # FastAPI backend
├── frontend/            # React frontend
├── experiments/         # Training and evaluation scripts
├── notebooks/           # Jupyter notebooks for analysis
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Train a baseline model
```bash
python experiments/train_baseline.py --dataset mnist --epochs 10
```

### Evaluate attacks
```bash
python experiments/evaluate_attacks.py --model-path models/cnn_mnist.pth --epsilon 0.3
```

### Evaluate defenses
```bash
python experiments/evaluate_defenses.py --model-path models/cnn_mnist.pth
```

### Run API server
```bash
uvicorn src.api.app:app --reload
```

### Run frontend
```bash
cd frontend && npm install && npm start
```

## Implemented Attacks

- **FGSM**: Fast Gradient Sign Method
- **PGD**: Projected Gradient Descent
- **BIM**: Basic Iterative Method
- **C&W**: Carlini-Wagner L2 Attack
- **DeepFool**: Minimal perturbation attack

## Implemented Defenses

- **Adversarial Training**: Train with adversarial examples
- **Defensive Distillation**: Knowledge distillation defense
- **Input Transformations**: Gaussian blur, bit depth reduction, median filter, random resizing, noise injection

## API Endpoints

- `POST /predict`: Make prediction on an image
- `POST /attack`: Generate adversarial example
- `POST /defend`: Apply defense to an image
- `GET /health`: Health check
