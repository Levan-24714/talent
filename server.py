import os
import uuid
from pathlib import Path
from typing import Optional, Any, List, Dict

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification

# ========================= PATHS =========================
ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
RUNS_DIR = ROOT / "runs"
UPLOADS_DIR = ROOT / "uploads"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(ROOT / "hf_model")))

STATIC_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# ========================= APP =========================
app = FastAPI(title="Product Category Classification API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

@app.get("/", response_class=FileResponse)
def index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(500, "static/index.html not found")
    return FileResponse(idx)

# ========================= MODEL =========================
TOKENIZER: Optional[Any] = None
MODEL: Optional[Any] = None
DEVICE: Optional[torch.device] = None

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

@app.on_event("startup")
def load_model():
    global TOKENIZER, MODEL, DEVICE

    if not MODEL_DIR.exists():
        raise RuntimeError(f"MODEL_DIR not found: {MODEL_DIR.resolve()}")

    # check minimal files
    w = MODEL_DIR / "model.safetensors"
    c = MODEL_DIR / "config.json"
    if not w.exists() or not c.exists():
        raise RuntimeError(
            f"Model folder must contain at least config.json + model.safetensors. Current: {MODEL_DIR.resolve()}"
        )

    DEVICE = pick_device()

    cfg = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
    # Model này phải là sequence classification để ra logits lớp
    if not hasattr(cfg, "num_labels") or cfg.num_labels is None:
        raise RuntimeError("Config does not look like a classification model (missing num_labels).")

    TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=True)
    MODEL = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=(torch.float16 if DEVICE.type == "cuda" else torch.float32),
    ).to(DEVICE).eval()

    n_labels = int(getattr(cfg, "num_labels", 0))
    print(f"[INIT] model_dir={MODEL_DIR} device={DEVICE} num_labels={n_labels}")

def _softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)

@torch.no_grad()
def classify_texts(texts: List[str], topk: int = 3, max_length: int = 256) -> List[Dict]:
    if MODEL is None or TOKENIZER is None or DEVICE is None:
        raise HTTPException(503, "Model not loaded")

    texts = [t.strip() for t in texts]
    if any(len(t) == 0 for t in texts):
        raise HTTPException(400, "Empty text found")

    enc = TOKENIZER(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    out = MODEL(**enc)
    probs = _softmax(out.logits).detach().cpu().numpy()  # (B, C)

    # label mapping (nếu có id2label trong config)
    id2label = getattr(MODEL.config, "id2label", None)
    def lab(i: int) -> str:
        if isinstance(id2label, dict) and str(i) in id2label:
            return str(id2label[str(i)])
        if isinstance(id2label, dict) and i in id2label:
            return str(id2label[i])
        return str(i)

    results = []
    for p in probs:
        idx = np.argsort(-p)[:topk]
        results.append({
            "pred_label": lab(int(idx[0])),
            "pred_score": float(p[idx[0]]),
            "topk": [{"label": lab(int(i)), "score": float(p[i])} for i in idx]
        })
    return results

def detect_text_column(df: pd.DataFrame) -> str:
    # ưu tiên các cột hay gặp
    candidates = ["text", "description", "desc", "name", "title", "product", "content"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: cột đầu tiên
    return str(df.columns[0])

# ========================= API =========================
@app.post("/classify")
def api_classify(
    text: str = Form(...),
    topk: int = Form(3),
    max_length: int = Form(256),
):
    r = classify_texts([text], topk=int(topk), max_length=int(max_length))[0]
    return JSONResponse(r)

@app.post("/classify_file")
async def api_classify_file(
    file: UploadFile = File(...),
    column: Optional[str] = Form(None),
    topk: int = Form(1),
    max_length: int = Form(256),
):
    # read file
    suffix = (Path(file.filename or "").suffix or "").lower()
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    tmp_id = uuid.uuid4().hex
    tmp_path = UPLOADS_DIR / f"{tmp_id}{suffix}"
    tmp_path.write_bytes(data)

    if suffix in [".csv"]:
        df = pd.read_csv(tmp_path)
    elif suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(tmp_path)
    else:
        raise HTTPException(400, "Only CSV/XLSX supported")

    if df.shape[0] == 0:
        raise HTTPException(400, "No rows in file")

    col = column if (column and column in df.columns) else detect_text_column(df)
    texts = df[col].astype(str).fillna("").tolist()

    # batch inference để đỡ tốn RAM
    B = 32
    preds, scores = [], []
    for i in range(0, len(texts), B):
        batch = texts[i:i+B]
        rr = classify_texts(batch, topk=int(max(1, topk)), max_length=int(max_length))
        preds.extend([x["pred_label"] for x in rr])
        scores.extend([x["pred_score"] for x in rr])

    df["pred_label"] = preds
    df["pred_score"] = scores

    out_name = f"classified_{tmp_id}.csv"
    out_path = RUNS_DIR / out_name
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    return JSONResponse({
        "rows": int(df.shape[0]),
        "text_column": col,
        "download_url": f"/runs/{out_name}",
        "preview": df.head(10).to_dict(orient="records"),
    })
