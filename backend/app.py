
import io
import os
import sys
from pathlib import Path

# Limit CPU threads to reduce memory usage on Render Free.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn.functional as F

from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, jsonify, render_template, request
from torchvision import transforms


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import build_model

app = Flask(
    __name__,
    template_folder=str(ROOT / "frontend" / "templates"),
    static_folder=str(ROOT / "frontend" / "static")
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if DEVICE.type == "cpu":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

CKPT = ROOT / "models" / "best_model.pth"

MODEL = None
CLASSES = []

MAX_IMAGE_PIXELS = 40_000_000


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

def load_model():

    global MODEL, CLASSES

    if not CKPT.exists():
        print("[WARNING] Model checkpoint not found:", CKPT)
        return

    try:
        print("[INFO] Loading trained model...")

        # Load checkpoint directly onto selected device.
        data = torch.load(
            CKPT,
            map_location=DEVICE,
            weights_only=True
        )

        CLASSES = data["class_names"]

        MODEL = build_model(len(CLASSES))

        MODEL.load_state_dict(
            data["model_state_dict"]
        )

        MODEL.to(DEVICE)
        MODEL.eval()

        # Release checkpoint dictionary after loading weights.
        del data

        print("[SUCCESS] Model loaded successfully.")
        print("[INFO] Device:", DEVICE)
        print("[INFO] Number of classes:", len(CLASSES))

    except Exception as e:
        MODEL = None
        CLASSES = []
        print("[MODEL ERROR]", str(e))


load_model()


# ============================================================
# 4. HOME PAGE
# ============================================================

@app.get("/")
def home():
    return render_template("index.html")


# ============================================================
# 5. MODEL STATUS API
# ============================================================

@app.get("/api/status")
def status():

    return jsonify({
        "model_ready": MODEL is not None,
        "device": str(DEVICE),
        "num_classes": len(CLASSES)
    })


# ============================================================
# 6. CROP DISEASE PREDICTION API
# ============================================================

@app.post("/api/predict")
def predict():

    if MODEL is None:
        return jsonify({
            "error": "Trained model is not available."
        }), 503

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({
            "error": "No file selected."
        }), 400

    try:
        # Open image and reduce its dimensions before inference.
        with Image.open(file.stream) as original:

            if original.width * original.height > MAX_IMAGE_PIXELS:
                return jsonify({
                    "error": "Image dimensions are too large."
                }), 400

            image = ImageOps.exif_transpose(original)
            image = image.convert("RGB")
            image = image.resize(
                (224, 224),
                Image.Resampling.BILINEAR
            )

        # Prepare input tensor.
        x = PREPROCESS(image).unsqueeze(0).to(DEVICE)

        # Inference without gradient calculation.
        with torch.inference_mode():

            outputs = MODEL(x)

            probs = F.softmax(outputs, dim=1)[0]

            scores, indices = torch.topk(
                probs,
                k=min(5, len(CLASSES))
            )

            # Convert output tensors to normal Python values.
            scores_list = scores.cpu().tolist()
            indices_list = indices.cpu().tolist()

            predicted_class = CLASSES[indices_list[0]]

            healthy = "healthy" in predicted_class.lower()

            condition = (
                "Healthy"
                if healthy
                else "Potential disease detected"
            )

            result = {
                "predicted_class": predicted_class,

                "condition": condition,

                "status": "healthy" if healthy else "diseased",

                "score": round(
                    scores_list[0] * 100, 2
                ),

                "top_predictions": [
                    {
                        "class_name": CLASSES[index],
                        "score": round(score * 100, 2)
                    }
                    for score, index in zip(
                        scores_list,
                        indices_list
                    )
                ],

                "note": (
                    "Model score is not a calibrated probability. "
                    "Confirm findings with an agricultural expert."
                )
            }

        # Release temporary references.
        del x, outputs, probs, scores, indices

        return jsonify(result)

    except (UnidentifiedImageError, OSError, ValueError) as e:

        print("[IMAGE ERROR]", str(e))

        return jsonify({
            "error": "Invalid image. Upload a valid JPG, PNG or WEBP image."
        }), 400

    except Exception as e:

        print("[PREDICTION ERROR]", repr(e))

        return jsonify({
            "error": "Prediction failed. Please try another image."
        }), 500


# ============================================================
# 7. FILE SIZE ERROR HANDLER
# ============================================================

@app.errorhandler(413)
def too_large(e):

    return jsonify({
        "error": "Maximum image size is 10 MB."
    }), 413


# ============================================================
# 8. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return jsonify({
        "status": "ok",
        "model_ready": MODEL is not None
    })
