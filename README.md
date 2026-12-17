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

## Evaluation Results

Full CIFAR-10 results are in `verify_results.json` (Colab T4, ε=8/255, seed=42).

**Note on C&W L2 — adversarially trained model:** the `adv_trained.CW_L2` numbers
in `verify_results.json` are invalid. The binary search used `c_init=0.01` with 5
steps, capping the largest `c` tried at 0.32 — far below what a robust model
requires. Use `rerun_cw_results.json` instead: `c_init=1.0`, 9 steps (max c=256),
99.96% success rate, mean L2=0.74 on 10,000 images.

## API Endpoints

- `POST /predict`: Make prediction on an image
- `POST /attack`: Generate adversarial example
- `POST /defend`: Apply defense to an image
- `GET /health`: Health check
