
import io
import sys
import re
import shutil
import subprocess
import threading
import webbrowser

from pathlib import Path
from threading import Timer

import torch
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError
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
    static_folder=str(ROOT / "frontend" / "static"
))

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CKPT = ROOT / "models" / "best_model.pth"

MODEL = None
CLASSES = []


# ============================================================
# 2. TERMINAL COLORS
# ============================================================

GREEN = "\033[1;92m"
YELLOW = "\033[1;93m"
CYAN = "\033[1;96m"
RED = "\033[1;91m"
RESET = "\033[0m"
BOLD = "\033[1m"


# ============================================================
# 3. IMAGE PREPROCESSING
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
# 4. LOAD TRAINED MODEL
# ============================================================

def load_model():

    global MODEL, CLASSES

    if not CKPT.exists():

        print(f"\n{YELLOW}[WARNING] Trained model not found!{RESET}")
        print("Expected location:", CKPT)

        return

    try:

        print("\n[INFO] Loading trained model...")

        data = torch.load(
            CKPT,
            map_location=DEVICE
        )

        CLASSES = data["class_names"]

        MODEL = build_model(len(CLASSES))

        MODEL.load_state_dict(
            data["model_state_dict"]
        )

        MODEL.to(DEVICE)
        MODEL.eval()

        print(f"{GREEN}[SUCCESS] Model loaded successfully.{RESET}")
        print("[INFO] Device:", DEVICE)
        print("[INFO] Number of classes:", len(CLASSES))

    except Exception as e:

        MODEL = None

        print(f"{RED}[MODEL ERROR] {e}{RESET}")


load_model()


# ============================================================
# 5. HOME PAGE
# ============================================================

@app.get("/")
def home():

    return render_template("index.html")


# ============================================================
# 6. MODEL STATUS API
# ============================================================

@app.get("/api/status")
def status():

    return jsonify({

        "model_ready": MODEL is not None,

        "device": str(DEVICE),

        "num_classes": len(CLASSES)

    })


# ============================================================
# 7. CROP DISEASE PREDICTION API
# ============================================================

@app.post("/api/predict")
def predict():

    if MODEL is None:

        return jsonify({

            "error": "Trained model not found. Run the training script first."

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

        image = Image.open(
            io.BytesIO(file.read())
        ).convert("RGB")

    except (UnidentifiedImageError, OSError):

        return jsonify({

            "error": "Invalid image. Upload JPG, PNG or WEBP."

        }), 400

    try:

        x = PREPROCESS(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            outputs = MODEL(x)

            probs = F.softmax(outputs, dim=1)[0]

            scores, idx = torch.topk(
                probs,
                k=min(5, len(CLASSES))
            )

        predicted_class = CLASSES[int(idx[0])]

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
                float(scores[0]) * 100,
                2
            ),

            "top_predictions": [

                {
                    "class_name": CLASSES[int(i)],

                    "score": round(
                        float(s) * 100,
                        2
                    )
                }

                for s, i in zip(scores, idx)

            ],

            "note": (
                "Model score is not a calibrated probability. "
                "Confirm findings with an agricultural expert."
            )

        }

        return jsonify(result)

    except Exception as e:

        print(f"{RED}[PREDICTION ERROR] {e}{RESET}")

        return jsonify({

            "error": "Prediction failed. Please try another image."

        }), 500


# ============================================================
# 8. FILE SIZE ERROR HANDLER
# ============================================================

@app.errorhandler(413)
def too_large(e):

    return jsonify({

        "error": "Maximum image size is 10 MB."

    }), 413


# ============================================================
# 9. AUTOMATIC CLOUDFLARE PUBLIC TUNNEL WITH AUTO-RESTART
# ============================================================

STOP_EVENT = threading.Event()
TUNNEL_PROCESS = None
TUNNEL_PROCESS_LOCK = threading.Lock()


def find_cloudflared():
    """Find cloudflared from PATH or common Windows install locations."""

    cloudflared = shutil.which("cloudflared")

    if cloudflared:
        return cloudflared

    possible_paths = [
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
    ]

    for path in possible_paths:
        if path.exists():
            return str(path)

    return None


def print_public_link(public_url):
    """Display and copy the current Quick Tunnel URL."""

    print("\n\n")
    print(f"{GREEN}{BOLD}" + "=" * 70 + f"{RESET}")
    print(f"{GREEN}{BOLD}       CROP DISEASE AI - PUBLIC DEMO LINK{RESET}")
    print(f"{GREEN}{BOLD}" + "=" * 70 + f"{RESET}")
    print(f"\n{YELLOW}{BOLD}  SHARE THIS LINK WITH YOUR TEAM:{RESET}\n")
    print(f"{CYAN}{BOLD}  {public_url}{RESET}\n")
    print(f"{GREEN}{BOLD}" + "=" * 70 + f"{RESET}")

    try:
        import pyperclip
        pyperclip.copy(public_url)
        print(f"\n{GREEN}[SUCCESS] Public link copied to clipboard.{RESET}")
    except Exception as e:
        print(f"\n{YELLOW}[INFO] Could not copy automatically: {e}{RESET}")
        print(f"{YELLOW}[INFO] Copy the public URL manually.{RESET}")

    try:
        webbrowser.open(public_url)
    except Exception as e:
        print(f"{YELLOW}[INFO] Browser could not be opened automatically: {e}{RESET}")


def start_public_tunnel():
    """Run cloudflared and restart it if its process exits unexpectedly."""

    global TUNNEL_PROCESS

    retry_delay = 5
    max_retry_delay = 30

    while not STOP_EVENT.is_set():
        cloudflared = find_cloudflared()

        if not cloudflared:
            print(f"\n{RED}[ERROR] Cloudflare Tunnel executable not found.{RESET}")
            print("Install cloudflared or add it to PATH.")
            return

        print(f"\n{YELLOW}[INFO] Starting Cloudflare public tunnel...{RESET}")

        try:
            process = subprocess.Popen(
                [
                    cloudflared,
                    "tunnel",
                    "--url",
                    "http://127.0.0.1:5000",
                    "--no-autoupdate",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )

            with TUNNEL_PROCESS_LOCK:
                TUNNEL_PROCESS = process

            url_found_for_this_process = False

            if process.stdout is not None:
                for line in process.stdout:
                    if STOP_EVENT.is_set():
                        break

                    clean_line = line.rstrip()
                    print("[TUNNEL]", clean_line)

                    match = re.search(
                        r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
                        clean_line,
                    )

                    if match and not url_found_for_this_process:
                        public_url = match.group(0)
                        url_found_for_this_process = True
                        print_public_link(public_url)
                        retry_delay = 5

            if STOP_EVENT.is_set():
                break

            return_code = process.poll()
            if return_code is None:
                return_code = process.wait()

            print(
                f"\n{RED}[TUNNEL STOPPED] cloudflared exited with code "
                f"{return_code}.{RESET}"
            )

        except Exception as e:
            print(f"\n{RED}[TUNNEL ERROR] {e}{RESET}")

        finally:
            with TUNNEL_PROCESS_LOCK:
                if TUNNEL_PROCESS is not None and TUNNEL_PROCESS.poll() is not None:
                    TUNNEL_PROCESS = None

        if not STOP_EVENT.is_set():
            print(
                f"{YELLOW}[INFO] Retrying Cloudflare tunnel in "
                f"{retry_delay} seconds...{RESET}"
            )
            if STOP_EVENT.wait(retry_delay):
                break
            retry_delay = min(retry_delay * 2, max_retry_delay)

    print(f"\n{YELLOW}[INFO] Cloudflare tunnel supervisor stopped.{RESET}")


def stop_public_tunnel():
    """Stop the active cloudflared child process during application shutdown."""

    global TUNNEL_PROCESS

    STOP_EVENT.set()

    with TUNNEL_PROCESS_LOCK:
        process = TUNNEL_PROCESS

    if process is not None and process.poll() is None:
        print(f"\n{YELLOW}[INFO] Stopping Cloudflare tunnel...{RESET}")
        process.terminate()

        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    with TUNNEL_PROCESS_LOCK:
        TUNNEL_PROCESS = None


# ============================================================
# 10. START APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print(f"{GREEN}{BOLD}          CROP DISEASE DETECTION AI{RESET}")
    print("=" * 70)

    print("\n[INFO] Starting Flask application...")
    print("[INFO] Device:", DEVICE)
    print("[INFO] Model ready:", MODEL is not None)
    print("[INFO] Number of classes:", len(CLASSES))

    # Start Cloudflare supervisor in the background.
    tunnel_thread = threading.Thread(
        target=start_public_tunnel,
        name="cloudflare-tunnel-supervisor",
        daemon=True,
    )
    tunnel_thread.start()

    # Open the local application after Flask has had time to start.
    Timer(
        2.0,
        lambda: webbrowser.open("http://127.0.0.1:5000"),
    ).start()

    print("\n[LOCAL APP] http://127.0.0.1:5000")
    print("[NETWORK APP] http://0.0.0.0:5000")
    print(
        f"\n{YELLOW}[INFO] Keep this terminal running during the demo.{RESET}"
    )
    print(
        f"{YELLOW}[INFO] If the Cloudflare process exits, it will be restarted automatically.{RESET}"
    )

    try:
        app.run(
            host="0.0.0.0",
            port=5000,
            debug=False,
            use_reloader=False,
            threaded=True,
        )

    except KeyboardInterrupt:
        print(f"\n{YELLOW}[INFO] Application interrupted by user.{RESET}")

    finally:
        stop_public_tunnel()
        print(f"{GREEN}[INFO] Application shutdown complete.{RESET}")
