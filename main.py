import uuid
import logging
import time

from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uvicorn

from model import BERTClassifier
from data_manager import DataManager
from pdf_extractor import extract_text_from_pdf

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bert_api")

classifier: BERTClassifier = None
data_manager: DataManager = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global classifier, data_manager
    log.info("Starting up — initialising DataManager...")
    data_manager = DataManager()
    log.info("DataManager ready.")
    log.info("Initialising BERTClassifier (may load saved model)...")
    classifier = BERTClassifier()
    log.info("BERTClassifier ready. is_trained=%s", classifier.is_trained())
    yield
    log.info("Shutting down.")


app = FastAPI(title="BERT Document Classifier API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    log.debug("→ %s %s", request.method, request.url.path)
    response = await call_next(request)
    ms = (time.time() - start) * 1000
    log.debug("← %s %s  %dms", request.method, request.url.path, ms)
    return response

# Serve templates/ folder as /static so the browser can load app.js
app.mount("/static", StaticFiles(directory="templates"), name="static")


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _extract_text(content: bytes, filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return extract_text_from_pdf(content)
    try:
        return content.decode("utf-8", errors="ignore")
    except Exception:
        raise HTTPException(status_code=400, detail="Unsupported file type.")


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse("templates/index.html")


# ── Labels ────────────────────────────────────

@app.get("/labels")
def get_labels():
    return {"labels": data_manager.get_labels()}


@app.post("/labels")
def add_label(label: str = Form(...)):
    data_manager.add_label(label.strip())
    return {"message": f"Label '{label}' added.", "labels": data_manager.get_labels()}


# ── Training data upload ──────────────────────

@app.post("/upload-train")
async def upload_training_document(
    file: UploadFile = File(...),
    label: str = Form(...),
):
    label = label.strip()
    log.info("Upload train — file=%s  label=%s", file.filename, label)
    content = await file.read()
    log.debug("File size: %d bytes", len(content))
    text = _extract_text(content, file.filename)

    if not text.strip():
        log.warning("No text extracted from %s", file.filename)
        raise HTTPException(status_code=400, detail="Could not extract any text from the file.")

    log.debug("Extracted %d chars from %s", len(text), file.filename)
    data_manager.add_label(label)

    sample_id = str(uuid.uuid4())
    data_manager.add_training_sample(sample_id, text, label, file.filename)
    log.info("Sample saved — id=%s  total=%d", sample_id, data_manager.get_sample_count())

    return {
        "message": "Training document uploaded successfully.",
        "sample_id": sample_id,
        "label": label,
        "filename": file.filename,
        "text_preview": text[:200] + "..." if len(text) > 200 else text,
        "total_samples": data_manager.get_sample_count(),
    }


@app.get("/training-data")
def get_training_data():
    return data_manager.get_all_samples_summary()


# ── Train ─────────────────────────────────────

@app.post("/train")
def train_model():
    samples = data_manager.get_all_samples()
    labels = data_manager.get_labels()

    if len(samples) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 training samples before training.",
        )

    unique_labels_in_data = set(s["label"] for s in samples)
    if len(unique_labels_in_data) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need samples from at least 2 different labels to train.",
        )

    active_labels = [l for l in labels if l in unique_labels_in_data]
    log.info("Training started — samples=%d  labels=%s", len(samples), active_labels)

    try:
        result = classifier.train(samples, active_labels)
    except Exception as e:
        log.error("Training failed: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

    return {
        "message": "Model trained successfully.",
        "training_loss": result["training_loss"],
        "samples_used": result["samples_used"],
        "labels": result["labels"],
    }


# ── Predict ───────────────────────────────────

@app.post("/predict")
async def predict_file(file: UploadFile = File(...)):
    if not classifier.is_trained():
        raise HTTPException(
            status_code=400,
            detail="Model is not trained yet. Upload training data and call POST /train first.",
        )

    content = await file.read()
    text = _extract_text(content, file.filename)

    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text from the file.")

    result = classifier.predict(text)

    return {
        "filename": file.filename,
        "predicted_label": result["label"],
        "confidence": result["confidence"],
        "confidence_percent": f"{result['confidence'] * 100:.1f}%",
        "all_scores": result["all_scores"],
        "text_preview": text[:200] + "..." if len(text) > 200 else text,
    }


@app.post("/predict-text")
def predict_raw_text(text: str = Form(...)):
    if not classifier.is_trained():
        raise HTTPException(
            status_code=400,
            detail="Model is not trained yet.",
        )

    result = classifier.predict(text)

    return {
        "predicted_label": result["label"],
        "confidence": result["confidence"],
        "confidence_percent": f"{result['confidence'] * 100:.1f}%",
        "all_scores": result["all_scores"],
    }


# ── Status / Reset ────────────────────────────

@app.get("/model-status")
def model_status():
    return {
        "is_trained": classifier.is_trained(),
        "labels": data_manager.get_labels(),
        "training_samples": data_manager.get_sample_count(),
        "label_distribution": data_manager.get_all_samples_summary().get("by_label", {}),
    }


@app.delete("/reset")
def reset_all():
    data_manager.reset()
    classifier.reset()
    return {"message": "All training data and model have been reset."}


# ──────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
