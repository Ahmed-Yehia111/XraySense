from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from flask import Flask, jsonify, request, send_from_directory


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
WEIGHTS_DIR = ROOT / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

app = Flask(__name__)


class MyModel(nn.Module):
    """CNN architecture used when best_cnn_weights.pth was saved."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=0)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=0)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=0)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 35 * 35, 2)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        return self.fc(self.flatten(x))


class DenseNetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = tv_models.densenet121(weights=None)
        features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(features, 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        images = images.repeat(1, 3, 1, 1)
        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        images = (images - self.mean) / self.std
        return self.backbone(images)


class EfficientNetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = tv_models.efficientnet_b0(weights=None)
        features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(features, 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        images = images.repeat(1, 3, 1, 1)
        images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        images = (images - self.mean) / self.std
        return self.backbone(images)


MODEL_CONFIG = {
    "cnn": ("CNN", MyModel, "best_cnn_weights.pth"),
    "densenet": ("DenseNet-121", DenseNetModel, "densenet121_best_weights.pth"),
    "efficientnet": ("EfficientNet-B0", EfficientNetModel, "efficientnet_b0_best_weights.pth"),
}
MODEL_CACHE = {}


def get_model(model_key):
    if model_key not in MODEL_CONFIG:
        raise ValueError("Unknown model selected.")
    if model_key not in MODEL_CACHE:
        _, model_class, filename = MODEL_CONFIG[model_key]
        weights_path = WEIGHTS_DIR / filename
        if not weights_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        model = model_class().to(DEVICE)
        state = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state)
        model.eval()
        MODEL_CACHE[model_key] = model
    return MODEL_CACHE[model_key]


@app.get("/")
def home():
    return send_from_directory(WEB_DIR, "index.html")


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    model_key = request.form.get("model", "densenet")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a chest X-ray image first."}), 400

    try:
        raw = np.frombuffer(uploaded.read(), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return jsonify({"error": "The uploaded file could not be read as an image."}), 400

        image = cv2.resize(image, (300, 300), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0) / 255.0
        image = image.to(DEVICE)

        model = get_model(model_key)
        with torch.inference_mode():
            probabilities = torch.softmax(model(image), dim=1)[0].cpu().tolist()

        predicted_index = int(np.argmax(probabilities))
        display_name = MODEL_CONFIG[model_key][0]
        return jsonify({
            "model": display_name,
            "prediction": CLASS_NAMES[predicted_index],
            "score": round(float(probabilities[predicted_index]) * 100, 1),
            "scores": {name: round(float(prob) * 100, 1) for name, prob in zip(CLASS_NAMES, probabilities)},
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False)
