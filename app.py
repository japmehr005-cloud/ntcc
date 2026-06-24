"""FastAPI web application for the generator-aware deepfake detector.

Serves a minimal local web interface that runs the full hierarchical pipeline
on an uploaded image:

    Stage 1 (4-class generator classifier)
        -> Experts (binary real-vs-fake per generator family)
        -> MoE router (fused fake probability + final decision)

Models are loaded ONCE at startup (not per request) and reused for inference.

Run locally:
    uvicorn app:app --reload

Then open http://127.0.0.1:8000 in a browser.
"""

from __future__ import annotations

import io
from typing import Dict

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.data.transforms import build_transforms
from src.models.autoencoder_detector import build_autoencoder_detector
from src.models.diffusion_detector import build_diffusion_detector
from src.models.gan_detector import build_gan_detector
from src.models.moe_router import build_moe_router, score_to_decision
from src.models.stage1_classifier import CLASS_NAMES, build_stage1_classifier

# --- Configuration ----------------------------------------------------------
CKPT_DIR = "outputs"
IMAGE_SIZE = 224
DECISION_THRESHOLD = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EXPERT_BUILDERS = {
    "gan": build_gan_detector,
    "autoencoder": build_autoencoder_detector,
    "diffusion": build_diffusion_detector,
}


class DetectionPipeline:
    """Holds the loaded models and runs inference on a single image.

    The pipeline is constructed once at startup. Missing checkpoints fall back
    to randomly-initialized weights (with a printed warning) so the app still
    starts and the UI remains testable before training has finished.
    """

    def __init__(self, ckpt_dir: str = CKPT_DIR, device: str = DEVICE) -> None:
        self.device = device
        self.transform = build_transforms(split="val", image_size=IMAGE_SIZE)

        print(f"[startup] loading models on device: {device}")
        stage1 = build_stage1_classifier(pretrained=False).to(device)
        self._load_state(stage1, f"{ckpt_dir}/stage1_best.pt")

        experts = {}
        for name, builder in EXPERT_BUILDERS.items():
            model = builder().to(device)
            self._load_state(model, f"{ckpt_dir}/{name}_best.pt")
            experts[name] = model

        # Assemble the Mixture-of-Experts router and switch to eval mode once.
        self.router = build_moe_router(stage1=stage1, experts=experts).to(device)
        self.router.eval()
        print("[startup] models ready.")

    def _load_state(self, model: torch.nn.Module, path: str) -> None:
        """Load a checkpoint's weights into `model` if the file exists."""
        try:
            ckpt = torch.load(path, map_location=self.device)
        except FileNotFoundError:
            print(f"[startup] WARNING: checkpoint not found: {path} (random init)")
            return
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        print(f"[startup] loaded {path}")

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Dict[str, object]:
        """Run the full pipeline on a PIL image and return a result dict."""
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

        # One forward pass exposes Stage 1 probs, expert outputs and the score.
        final_score, details = self.router.forward(tensor, return_details=True)
        decision = score_to_decision(final_score, threshold=DECISION_THRESHOLD)

        # Stage 1: softmax probabilities over the four generator classes.
        stage1_probs = details["stage1_probs"].squeeze(0).tolist()
        stage1 = {name: float(p) for name, p in zip(CLASS_NAMES, stage1_probs)}

        # Experts: each produces P(fake) in [0, 1].
        experts = {
            name: float(out.squeeze().item())
            for name, out in details["expert_outputs"].items()
        }

        final_value = float(final_score.squeeze().item())
        final_label = "fake" if int(decision["final_label"].squeeze().item()) == 1 else "real"

        return {
            "stage1": stage1,
            "experts": experts,
            "final_score": final_value,
            "final_label": final_label,
            "threshold": DECISION_THRESHOLD,
        }


# --- App setup --------------------------------------------------------------
app = FastAPI(title="Deepfake Detection", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Single shared pipeline instance (models loaded once).
pipeline = DetectionPipeline()


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page UI."""
    return FileResponse("templates/index.html")


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    """Accept an uploaded image, run the pipeline, and return JSON results."""
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file upload.")

    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()  # validate it is a real image before processing
        image = Image.open(io.BytesIO(contents))  # reopen (verify() exhausts it)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")

    try:
        result = pipeline.predict(image)
    except Exception as exc:  # surface inference errors as a clean 500
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    return JSONResponse(result)
