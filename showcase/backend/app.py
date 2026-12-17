from __future__ import annotations

import base64
import io
import logging
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

logger = logging.getLogger("lab-showcase.inference")
REPOSITORY_ROOT = Path(os.environ.get("LAB_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])).resolve()
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
SATELLITE_CLASSES = ["cloudy", "desert", "green_area", "water"]

app = FastAPI(
    title="LAB Showcase Inference",
    description="Local-only adapters for explicitly registered LAB model artifacts.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChurnCustomerInput(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: float = Field(ge=0, le=1_000_000)


class SentimentInput(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class GenerationInput(BaseModel):
    seed: int = Field(default=17, ge=0, le=2_147_483_647)
    generator: Literal["cnn", "mlp"] = "cnn"
    discriminator: Literal["cnn", "mlp"] | None = None


class SentimentModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dimension: int,
        hidden_dim: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embedding_dimension, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dimension,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embeddings = self.embed(tokens)
        _, (hidden, _) = self.lstm(embeddings)
        return self.fc(self.dropout(hidden[-1])).squeeze(-1)


class ChurnPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        input_size = 11
        for hidden_size in (256, 128, 64):
            layers.extend(
                [
                    nn.Linear(input_size, hidden_size),
                    nn.BatchNorm1d(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ]
            )
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class FaceGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(100, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent)


class FaceMLPGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 64 * 64, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 3 * 64 * 64),
            nn.Tanh(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.model(latent).view(-1, 3, 64, 64)


class FaceCNNDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image).view(-1, 1)


class FaceMLPDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 64 * 64, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image)


def _artifact(relative_path: str) -> Path:
    path = (REPOSITORY_ROOT / relative_path).resolve()
    if not path.is_relative_to(REPOSITORY_ROOT):
        raise HTTPException(status_code=500, detail="Invalid model artifact configuration.")
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Required model artifact is missing: {relative_path}")
    return path


def _load_state_dict(relative_path: str) -> dict[str, torch.Tensor]:
    try:
        value = torch.load(_artifact(relative_path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        logger.exception("Could not load safe tensor checkpoint %s", relative_path)
        raise HTTPException(status_code=503, detail=f"Could not load model checkpoint: {relative_path}") from error
    if not isinstance(value, dict) or not all(isinstance(item, torch.Tensor) for item in value.values()):
        raise HTTPException(status_code=503, detail=f"Checkpoint is not a plain tensor state dictionary: {relative_path}")
    return value


@lru_cache(maxsize=1)
def _load_churn_model() -> ChurnPredictor:
    model = ChurnPredictor()
    model.load_state_dict(_load_state_dict("experiment/models/ChurnPredictionModel.pth"), strict=True)
    return model.eval()


@lru_cache(maxsize=1)
def _load_churn_preprocessor() -> tuple[ColumnTransformer, np.ndarray]:
    dataset_path = _artifact("experiment/data/csv/tele-churn.csv")
    frame = pd.read_csv(dataset_path)
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame = frame.dropna().copy()
    frame["Churn"] = frame["Churn"].map({"Yes": 1, "No": 0})
    frame["payment_group"], payment_bins = pd.cut(frame["MonthlyCharges"], bins=5, retbins=True)
    targets = frame["Churn"]
    features = frame.drop(columns=["customerID", "Churn"])
    train_and_validation, _, target_train_and_validation, _ = train_test_split(
        features, targets, test_size=0.2, random_state=42
    )
    train_features, _, train_targets, _ = train_test_split(
        train_and_validation, target_train_and_validation, test_size=0.2, random_state=42
    )
    transformer = ColumnTransformer(
        [
            (
                "Onehot process",
                OneHotEncoder(drop="first"),
                ["gender", "SeniorCitizen", "Dependents", "OnlineSecurity", "StreamingMovies"],
            ),
            ("Ordinal sequence", OrdinalEncoder(), ["payment_group"]),
            (
                "Targeted locks",
                TargetEncoder(),
                ["payment_group", "StreamingMovies", "PaymentMethod"],
            ),
        ]
    )
    transformer.fit(train_features, train_targets)
    return transformer, payment_bins


@lru_cache(maxsize=1)
def _load_sentiment() -> tuple[SentimentModel, dict[str, int], int]:
    relative_path = "experiment/notebooks/sentiment_lstm.pth"
    try:
        checkpoint = torch.load(_artifact(relative_path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        logger.exception("Could not load safe sentiment checkpoint")
        raise HTTPException(status_code=503, detail="Could not load sentiment checkpoint.") from error
    if not isinstance(checkpoint, dict):
        raise HTTPException(status_code=503, detail="Sentiment checkpoint metadata is missing.")
    try:
        vocabulary = checkpoint["vocab_to_int"]
        sequence_length = int(checkpoint["seq_len"])
        model = SentimentModel(
            vocab_size=int(checkpoint["vocab_size"]),
            embedding_dimension=int(checkpoint["embeding_dimension"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            n_layers=int(checkpoint["n_layers"]),
            dropout=0.3,
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        logger.exception("Sentiment checkpoint does not match the notebook model.")
        raise HTTPException(status_code=503, detail="Sentiment checkpoint does not match its documented model.") from error
    if not isinstance(vocabulary, dict) or sequence_length < 1:
        raise HTTPException(status_code=503, detail="Sentiment vocabulary or sequence length is invalid.")
    return model.eval(), vocabulary, sequence_length


@lru_cache(maxsize=4)
def _load_face_model(model_type: str) -> nn.Module:
    architectures: dict[str, tuple[type[nn.Module], str]] = {
        "cnn_generator": (FaceGenerator, "experiment/models/CNN_generator.pth"),
        "mlp_generator": (FaceMLPGenerator, "experiment/models/MLPGenerator.pth"),
        "cnn_discriminator": (FaceCNNDiscriminator, "experiment/models/CNN_discriminators.pth"),
        "mlp_discriminator": (FaceMLPDiscriminator, "experiment/models/MLPDiscriminator.pth"),
    }
    if model_type not in architectures:
        raise HTTPException(status_code=422, detail="Unknown face model.")
    architecture, artifact = architectures[model_type]
    model = architecture()
    model.load_state_dict(_load_state_dict(artifact), strict=True)
    return model.eval()


@lru_cache(maxsize=1)
def _load_satellite_model() -> nn.Module:
    relative_path = "experiment/models/Satellite-Classifier-model.pkl"
    try:
        with _artifact(relative_path).open("rb") as artifact:
            loaded: Any = pickle.load(artifact)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError, RuntimeError) as error:
        logger.exception("Could not load the explicitly trusted satellite model.")
        raise HTTPException(status_code=503, detail="Could not load the satellite model artifact.") from error
    if isinstance(loaded, nn.Module):
        model = loaded
    elif isinstance(loaded, dict) and all(isinstance(value, torch.Tensor) for value in loaded.values()):
        model = torchvision.models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(1280, 4))
        model.load_state_dict(loaded, strict=True)
    else:
        raise HTTPException(status_code=503, detail="Satellite artifact has an unsupported model format.")
    return model.cpu().eval()


@lru_cache(maxsize=1)
def _load_digit_pipeline() -> tuple[Any, StandardScaler, LabelBinarizer]:
    relative_path = "experiment/notebooks/digit_pipeline.joblib"
    try:
        bundle = joblib.load(_artifact(relative_path))
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, ImportError, RuntimeError) as error:
        logger.exception("Could not load the explicitly trusted digit pipeline.")
        raise HTTPException(status_code=503, detail="Could not load the digit pipeline artifact.") from error
    if not isinstance(bundle, dict) or not all(key in bundle for key in ("model", "scaler", "label")):
        raise HTTPException(status_code=503, detail="Digit pipeline artifact is incomplete.")
    model, scaler, labels = bundle["model"], bundle["scaler"], bundle["label"]
    if not isinstance(scaler, StandardScaler) or not isinstance(labels, LabelBinarizer):
        raise HTTPException(status_code=503, detail="Digit pipeline preprocessing is not the documented format.")
    if getattr(scaler, "n_features_in_", None) != 784:
        raise HTTPException(status_code=503, detail="Digit pipeline does not accept 28-by-28 images.")
    return model, scaler, labels


PROJECT_CATALOG: list[dict[str, Any]] = [
    {
        "project_id": "satellite-classification",
        "title": "Antariksha Chakshu",
        "available": True,
        "input_kind": "image",
        "model": "EfficientNet-B0 satellite classifier",
        "reason": "Uses the local four-class EfficientNet artifact and the preprocessing documented by the satellite app.",
    },
    {
        "project_id": "brain-mri",
        "title": "Brain MRI Exploration",
        "available": False,
        "input_kind": None,
        "model": None,
        "reason": "The notebook contains candidate architectures but no trained checkpoint is present.",
    },
    {
        "project_id": "customer-churn",
        "title": "Customer Churn",
        "available": True,
        "input_kind": "customer",
        "model": "ChurnPredictor checkpoint",
        "reason": "Accepts ordinary customer fields. The adapter rebuilds the notebook's feature transforms from its source CSV and split.",
    },
    {
        "project_id": "face-generation",
        "title": "Face Generation",
        "available": True,
        "input_kind": "seed",
        "model": "CNN generator",
        "reason": "Choose either saved generator; optionally compare its output with the matching CNN or MLP discriminator.",
    },
    {
        "project_id": "sentiment-sequence",
        "title": "Sentiment Sequence Models",
        "available": True,
        "input_kind": "text",
        "model": "Sentiment LSTM",
        "reason": "Uses the vocabulary, sequence length, and architecture metadata stored alongside the tensor weights.",
    },
    {
        "project_id": "digit-recognition",
        "title": "Digit Recognition",
        "available": True,
        "input_kind": "image",
        "model": "Perceptron pipeline",
        "reason": "Uses the trained 28×28 image scaler and Perceptron pipeline saved by the digit notebook.",
    },
    {
        "project_id": "workspace-pricing",
        "title": "Workspace Price Tier",
        "available": False,
        "input_kind": None,
        "model": None,
        "reason": "The notebook fits a baseline model but does not save a trained model or fitted scaler.",
    },
    {
        "project_id": "stock-forecasting",
        "title": "RNN vs LSTM",
        "available": False,
        "input_kind": None,
        "model": None,
        "reason": "The notebook trains a sequence model but no trained checkpoint or fitted scaler is present.",
    },
]


@app.get("/api/inference/health")
def health() -> dict[str, str]:
    return {"status": "ok", "device": "cpu"}


@app.get("/api/inference/catalog")
def inference_catalog() -> dict[str, list[dict[str, Any]]]:
    return {"projects": PROJECT_CATALOG}


async def _read_image(upload: UploadFile) -> Image.Image:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 8 MiB limit.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(status_code=415, detail="Use a JPEG, PNG, or WebP image.")
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image exceeds the 16-megapixel limit.")
        image.load()
        return image
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=415, detail="Uploaded file is not a supported image.") from error
    except OSError as error:
        raise HTTPException(status_code=400, detail="Image file could not be decoded.") from error


def _to_png_base64(tensor: torch.Tensor) -> str:
    image = tensor.detach().cpu().clamp(-1, 1).add(1).div(2)
    image = image.mul(255).byte().permute(1, 2, 0).numpy()
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.post("/api/inference/satellite-classification")
async def predict_satellite(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    image = await _read_image(file)
    model = _load_satellite_model()
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(values).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    with torch.inference_mode():
        probabilities = torch.softmax(model(((tensor - mean) / std).unsqueeze(0)), dim=1)[0]
    classes = SATELLITE_CLASSES
    index = int(probabilities.argmax())
    return {
        "prediction": classes[index],
        "confidence": float(probabilities[index]),
        "scores": [{"label": label, "score": float(probabilities[i])} for i, label in enumerate(classes)],
    }


@app.post("/api/inference/digit-recognition")
async def predict_digit(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    image = await _read_image(file)
    model, scaler, labels = _load_digit_pipeline()
    resized = image.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    values = np.asarray(resized, dtype=np.float32)
    if values.max() > 0:
        values = values / values.max() * 255
    transformed = scaler.transform(values.reshape(1, 784))
    scores = np.asarray(model.decision_function(transformed)).reshape(-1)
    classes = labels.classes_
    index = int(np.argmax(scores))
    shifted_scores = scores - scores.max()
    normalized = np.exp(shifted_scores) / np.exp(shifted_scores).sum()
    return {
        "prediction": str(classes[index]),
        "score": float(normalized[index]),
        "scores": [{"label": str(label), "score": float(normalized[i])} for i, label in enumerate(classes)],
    }


@app.post("/api/inference/customer-churn")
def predict_churn(payload: ChurnCustomerInput) -> dict[str, Any]:
    preprocessor, payment_bins = _load_churn_preprocessor()
    if not payment_bins[0] <= payload.MonthlyCharges <= payment_bins[-1]:
        raise HTTPException(
            status_code=422,
            detail=f"Monthly charges must be between {payment_bins[0]:.2f} and {payment_bins[-1]:.2f}.",
        )
    row = pd.DataFrame([payload.model_dump()])
    row["payment_group"] = pd.cut(row["MonthlyCharges"], bins=payment_bins)
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    values = np.asarray(transformed, dtype=np.float32)
    if values.shape != (1, 11) or not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="Customer profile did not produce the 11 model features expected by the checkpoint.")
    model = _load_churn_model()
    with torch.inference_mode():
        probability = float(torch.sigmoid(model(torch.from_numpy(values))).item())
    return {
        "prediction": "churn" if probability >= 0.5 else "no churn",
        "confidence": max(probability, 1 - probability),
        "churn_probability": probability,
    }


@app.post("/api/inference/sentiment-sequence")
def predict_sentiment(payload: SentimentInput) -> dict[str, Any]:
    model, vocabulary, sequence_length = _load_sentiment()
    text = re.sub(r"[^a-z0-9\s]", "", payload.text.lower())
    words = text.split()
    tokens = [int(vocabulary[word]) for word in words if word in vocabulary][:sequence_length]
    padded = [0] * sequence_length
    if tokens:
        padded[-len(tokens) :] = tokens
    with torch.inference_mode():
        probability = float(torch.sigmoid(model(torch.tensor([padded], dtype=torch.long))).item())
    return {
        "prediction": "positive" if probability >= 0.5 else "negative",
        "confidence": probability if probability >= 0.5 else 1 - probability,
        "positive_probability": probability,
        "known_tokens": len(tokens),
        "input_words": len(words),
    }


@app.post("/api/inference/face-generation")
def generate_face(payload: GenerationInput) -> dict[str, Any]:
    model = _load_face_model(f"{payload.generator}_generator")
    generator = torch.Generator(device="cpu").manual_seed(payload.seed)
    latent_shape = (1, 100, 1, 1) if payload.generator == "cnn" else (1, 3, 64, 64)
    latent = torch.randn(latent_shape, generator=generator)
    with torch.inference_mode():
        result = model(latent)[0]
        response: dict[str, Any] = {
            "seed": payload.seed,
            "width": 64,
            "height": 64,
            "generator": payload.generator,
            "image_png_base64": _to_png_base64(result),
        }
        if payload.discriminator:
            discriminator = _load_face_model(f"{payload.discriminator}_discriminator")
            score = float(discriminator(result.unsqueeze(0)).item())
            response["discriminator"] = payload.discriminator
            response["discriminator_score"] = score
    return response


@app.post("/api/inference/{project_id}")
def unavailable_project_inference(project_id: str) -> None:
    project = next((item for item in PROJECT_CATALOG if item["project_id"] == project_id), None)
    if project is None:
        raise HTTPException(status_code=404, detail="Unknown project inference adapter.")
    if not project["available"]:
        raise HTTPException(status_code=409, detail=project["reason"])
    raise HTTPException(status_code=405, detail="Use the project-specific input endpoint.")
