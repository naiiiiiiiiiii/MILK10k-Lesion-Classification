"""
m5_final/predict.py
-------------------
Inference module for a single dermoscopic image.
Loads model_11class.pt and returns 11 class probabilities.
"""

from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF",
    "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

_MODEL_CACHE = None


def get_model(weights_path=None):
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if weights_path is None:
        root = Path(__file__).resolve().parent.parent
        weights_path = root / "m5_final" / "model_11class.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))

    if Path(weights_path).exists():
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    _MODEL_CACHE = (model, device)
    return _MODEL_CACHE


def predict(image_path):
    """
    Accepts path to a JPEG image, returns dictionary of {class_name: probability}.
    """
    model, device = get_model()
    img = Image.open(image_path).convert("RGB")
    tensor = VAL_TRANSFORM(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    return {cls: float(p) for cls, p in zip(CLASSES, probs)}