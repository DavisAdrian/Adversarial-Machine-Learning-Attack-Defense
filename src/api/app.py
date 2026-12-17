"""FastAPI backend for adversarial ML demo."""

import io
import base64
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    PredictionRequest, PredictionResponse,
    AttackRequest, AttackResponse,
    DefenseRequest, DefenseResponse
)
from ..models.cnn import CNN
from ..attacks.fgsm import fgsm_attack
from ..attacks.pgd import pgd_attack
from ..attacks.bim import bim_attack
from ..defenses.input_transformation import InputTransformDefense

app = FastAPI(title="Adversarial ML Defense API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model (loaded on startup)
model = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@app.on_event("startup")
async def load_model():
    """Load the trained model on startup."""
    global model
    model = CNN(num_classes=10, input_channels=1)
    # Load weights if available
    try:
        model.load_state_dict(torch.load('models/cnn_mnist.pth', map_location=device))
    except FileNotFoundError:
        print("Warning: No pre-trained weights found. Using random initialization.")
    model = model.to(device)
    model.eval()


def decode_image(image_base64: str) -> torch.Tensor:
    """Decode base64 image to tensor."""
    image_bytes = base64.b64decode(image_base64)
    image = Image.open(io.BytesIO(image_bytes)).convert('L')
    image = image.resize((28, 28))
    tensor = torch.from_numpy(np.array(image)).float() / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    return tensor


def encode_image(tensor: torch.Tensor) -> str:
    """Encode tensor to base64 image."""
    array = (tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make prediction on an image."""
    try:
        image = decode_image(request.image).to(device)
        with torch.no_grad():
            output = model(image)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(dim=1).item()
            confidence = probabilities[0, prediction].item()

        return PredictionResponse(
            prediction=prediction,
            confidence=confidence,
            probabilities=probabilities[0].tolist()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/attack", response_model=AttackResponse)
async def attack(request: AttackRequest):
    """Generate adversarial example."""
    try:
        image = decode_image(request.image).to(device)
        label = torch.tensor([request.true_label]).to(device)

        attack_fns = {
            'fgsm': lambda: fgsm_attack(model, image, label, request.epsilon, device),
            'pgd': lambda: pgd_attack(model, image, label, request.epsilon,
                                      request.epsilon/4, 10, device),
            'bim': lambda: bim_attack(model, image, label, request.epsilon,
                                      request.epsilon/4, 10, device),
        }

        if request.attack_type not in attack_fns:
            raise HTTPException(status_code=400, detail=f"Unknown attack: {request.attack_type}")

        adv_image = attack_fns[request.attack_type]()

        with torch.no_grad():
            output = model(adv_image)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(dim=1).item()
            confidence = probabilities[0, prediction].item()

        perturbation = (adv_image - image).abs().max().item()

        return AttackResponse(
            adversarial_image=encode_image(adv_image),
            original_prediction=request.true_label,
            adversarial_prediction=prediction,
            confidence=confidence,
            perturbation_magnitude=perturbation
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/defend", response_model=DefenseResponse)
async def defend(request: DefenseRequest):
    """Apply defense to an image."""
    try:
        image = decode_image(request.image).to(device)

        defense = InputTransformDefense(transforms=request.defense_types)
        defended_image = defense(image)

        with torch.no_grad():
            output = model(defended_image)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(dim=1).item()
            confidence = probabilities[0, prediction].item()

        return DefenseResponse(
            defended_image=encode_image(defended_image),
            prediction=prediction,
            confidence=confidence,
            defense_applied=request.defense_types
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}
