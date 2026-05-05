# Intelligent Document Classification Engine

## Used Google's BERT Transformer — Fine-Tuned for Enterprise Document Intelligence

---

## What This Is

A production-ready AI backend that **reads, understands, and classifies any government or enterprise document** — PDFs, scanned forms, compliance reports, land records, licenses — in seconds, with confidence scores.

Built on **DistilBERT** (Google's pre-trained transformer with 66 million parameters), fine-tuned on your own domain-specific documents. No cloud dependency. No API cost. Runs entirely on-premise.

---
## Demo - Upload Documents and give label.
![Demo](image-1.png)

## The Problem It Solves

Large-scale government and enterprise operations process **thousands of documents daily** — mining licenses, land records, healthcare forms, compliance reports, grievance letters. Manual classification is:

- Slow (hours per batch)
- Error-prone (human fatigue)
- Unscalable (linear with headcount)
- A bottleneck for every downstream workflow

**This engine eliminates that bottleneck entirely.**

---
## Demo - Training and classification
![Demo](image-2.png)

## How It Works

```text
Any Document (PDF / TXT)
        ↓
  Text Extraction (PyMuPDF)
        ↓
  DistilBERT Transformer
  (understands meaning, not just keywords)
        ↓
  Fine-tuned Classification Head
  (trained on your domain labels)
        ↓
  { label: "Mining License", confidence: 97.3% }
        ↓
  Downstream Agent / Workflow receives label → acts automatically
```

Zero rule-writing. Zero regex. The model learns from examples — upload 10 PDFs per category, click Train, done.

---

## Key Capabilities

| Feature | Detail |
|---|---|
| **Model** | DistilBERT (Google) — 66M parameter transformer |
| **Training** | Fine-tune on your own labeled documents in minutes |
| **Input** | PDF, TXT — any length, auto-truncated to 512 tokens |
| **Output** | Predicted label + confidence % + full score distribution |
| **Labels** | Fully custom — you define them (Mining License, Land Record, Healthcare Form, etc.) |
| **Persistence** | Trained model saved to disk, reloaded on every restart |
| **API** | RESTful FastAPI backend — plug into any frontend or agentic workflow |
| **Cost** | Zero. No OpenAI, no cloud GPU, no per-call fees |
| **Deployment** | Runs fully on-premise — CPU only, no GPU required |

---

## Real-World Use Cases

- **Mining & Land Governance** — Auto-classify incoming license applications, land allotment requests, compliance filings
- **Healthcare** — Separate prescriptions, discharge summaries, insurance claims at ingestion
- **Single Window Portals** — Route incoming documents to correct department before any human sees them
- **Grievance Systems** — Classify citizen complaints by category for automatic escalation
- **Compliance Automation** — Flag regulatory documents for review agents instantly

---

## Architecture

```text
┌─────────────────────────────────────────┐
│              FastAPI Backend            │
│                                         │
│  /upload-train  →  Store labeled PDFs   │
│  /train         →  Fine-tune BERT       │
│  /predict       →  Classify new doc     │
│  /model-status  →  Health + stats       │
├─────────────────────────────────────────┤
│           DistilBERT Engine             │
│  • HuggingFace Transformers             │
│  • PyTorch CPU inference                │
│  • Model persisted in saved_model/      │
├─────────────────────────────────────────┤
│           Document Layer                │
│  • PyMuPDF — PDF text extraction        │
│  • UTF-8 TXT support                   │
│  • JSON data store — zero DB overhead  │
└─────────────────────────────────────────┘
```

---

## API Reference

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/` | Web UI |
| `POST` | `/labels` | Add a classification label |
| `POST` | `/upload-train` | Upload labeled document for training |
| `POST` | `/train` | Fine-tune model on uploaded data |
| `POST` | `/predict` | Classify a new document (file) |
| `POST` | `/predict-text` | Classify raw pasted text |
| `GET` | `/model-status` | Model health, label count, sample count |
| `DELETE` | `/reset` | Wipe all data and model |

---

## Setup

```bash
# 1. Clone
git clone <repo-url>
cd email_spam_classifier_ml

# 2. Create virtual environment
python -m venv ml_env
source ml_env/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
# → http://localhost:8000
```

**First training run:** DistilBERT weights (~250MB) download once from HuggingFace, cached permanently at `~/.cache/huggingface/`. Every restart after that is instant.

---

## Dependencies

```text
fastapi          — API framework
uvicorn          — ASGI server
transformers     — HuggingFace BERT models
torch            — PyTorch inference engine
pymupdf          — PDF text extraction
scikit-learn     — Accuracy metrics
python-multipart — File upload handling
accelerate       — Training optimization
```

---

## Why BERT Over Keyword Rules or Simple ML

| Approach | Accuracy | Maintenance | Handles Ambiguity |
|---|---|---|---|
| Keyword/Regex Rules | Low | High (breaks constantly) | No |
| TF-IDF + Naive Bayes | Medium | Medium | No |
| **BERT (this project)** | **High** | **None after training** | **Yes** |

BERT reads documents the way a human does — understanding **context and meaning**, not just word frequency. A document that says *"Permission is hereby granted for extraction of coal reserves"* and one that says *"Coal mining sanctioned under Section 4B"* both correctly classify as `Mining License` — even if neither contains the exact phrase.

---

## Designed For Scale

- Train once on representative samples → classify millions of documents
- Add new labels anytime — just upload examples and retrain
- Plug the `/predict` endpoint directly into any agentic pipeline, RPA workflow, or portal backend
- Swap DistilBERT for full BERT-Large or domain-specific models (LegalBERT, BioBERT) with one line change

---

## Author

Built by **Pratyus Kumar Mansingh** — AI Engineer specializing in Agentic AI systems, NLP pipelines, and Transformer based models.
