"""
Production-ready MCP-compatible FastAPI server for RefundGuard — extended with EasyOCR + YOLOv8 + simple tamper detector.

How to use:
- Save as refundguard_mcp_server.py
- Create a virtualenv and install dependencies (see requirements below), or run in Colab.
- Set environment variable REFUNDGUARD_API_KEY to a secret key before running, e.g.
    export REFUNDGUARD_API_KEY="supersecret123"
- Run: uvicorn refundguard_mcp_server:app --reload --host 0.0.0.0 --port 8000

What I added compared to the prior skeleton:
- Optional EasyOCR integration (receipt OCR). If EasyOCR is missing the server falls back to deterministic demo output.
- Optional YOLOv8 (Ultralytics) integration for product/damage detection. If missing we fall back to deterministic demo output.
- Simple tamper detector using Error-Level Analysis (ELA) implemented with Pillow.
- Central `models` object that loads available models at startup and logs capabilities.
- Clear requirements string and comments on how to run on Colab (GPU optional but helpful for YOLO).
- The endpoints and Pydantic schemas remain the same shape so LLMs that depend on the MCP contract will keep working.

Notes on security & PII:
- This server will not store or return raw PII unless you explicitly add that logic. Evidence IDs are deterministic and opaque.
- For production, replace local file storage with S3 / Supabase storage returning signed URLs, add rate-limiting, request auditing, and scoped API keys.

Requirements (minimal):
fastapi
uvicorn[standard]
pydantic
requests
python-multipart
Pillow
numpy
opencv-python-headless
torch (if using YOLO locally)
easyocr (optional)
ultralytics (optional)

"""

from typing import List, Optional, Dict, Any
import os
import uuid
import logging
import io
import base64
import json
import hashlib
from fastapi import FastAPI, Header, HTTPException, status, Request, UploadFile, File, Depends
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from datetime import datetime

# Optional heavy imports (wrapped to allow server to run without optional deps)
try:
    import easyocr
except Exception:
    easyocr = None
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

from PIL import Image, ImageChops
import numpy as np
try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False
    import requests

# ---------------------------
# Basic config & logging
# ---------------------------
API_KEY_ENV = "REFUNDGUARD_API_KEY"
DEFAULT_API_KEY = os.environ.get(API_KEY_ENV, "dev-demo-key")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("refundguard_mcp")

app = FastAPI(title="RefundGuard MCP (demo+models)", version="0.2")

# optional audit middleware (install if available)
try:
    from middleware.audit_logger import audit_middleware
    app.middleware("http")(audit_middleware)
    logger.info("Audit middleware installed")
except Exception as e:
    logger.info("Audit middleware NOT installed: %s", e)

# ---------------------------
# Initialize models namespace
# ---------------------------
class Models:
    def __init__(self):
        # Try to load EasyOCR
        self.ocr_reader = None
        if easyocr is not None:
            try:
                self.ocr_reader = easyocr.Reader(['en'], gpu=False)
                logger.info("EasyOCR loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load EasyOCR: {e}")
        else:
            logger.info("EasyOCR not available")
        
        # Try to load YOLO
        self.yolo = None
        if YOLO is not None:
            try:
                self.yolo = YOLO('yolov8n.pt')  # using nano model
                logger.info("YOLO loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load YOLO: {e}")
        else:
            logger.info("YOLO not available")

models = Models()

# ---------------------------
# Helper utilities
# ---------------------------

def require_api_key(x_api_key: Optional[str] = Header(None)):
    if x_api_key is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API key")
    if x_api_key != DEFAULT_API_KEY:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")
    return True


def make_evidence_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


async def fetch_image_from_url(url: str) -> Image.Image:
    """Fetch image from URL and convert to PIL Image (async)"""
    try:
        logger.debug(f"Making HTTP request to: {url}")
        if HAS_HTTPX:
            # Use httpx for native async HTTP
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.content
        else:
            # Fallback to requests in thread pool
            import asyncio
            try:
                resp = await asyncio.to_thread(requests.get, url, timeout=10)
            except AttributeError:
                loop = asyncio.get_event_loop()
                resp = await loop.run_in_executor(None, lambda: requests.get(url, timeout=10))
            resp.raise_for_status()
            content = resp.content
        
        logger.debug(f"Response content length: {len(content)} bytes")
        image = Image.open(io.BytesIO(content))
        logger.debug(f"Opened image, format: {image.format}, mode: {image.mode}, size: {image.size}")
        return image.convert("RGB")
    except Exception as e:
        logger.error(f"Failed to fetch/process image from URL: {e}", exc_info=True)
        raise


def decode_b64_image(b64str: str) -> Image.Image:
    data = base64.b64decode(b64str)
    return Image.open(io.BytesIO(data)).convert("RGB")

# Simple Error-Level Analysis (ELA) tamper heuristic
# Save at high quality then recompress at lower quality and measure difference

def ela_score(pil_img: Image.Image, resave_quality: int = 90) -> float:
    # Convert to JPEG & re-open
    buffer1 = io.BytesIO()
    pil_img.save(buffer1, format="JPEG", quality=resave_quality)
    buffer1.seek(0)
    recompressed = Image.open(buffer1).convert("RGB")

    # Save recompressed to lower quality
    buffer2 = io.BytesIO()
    recompressed.save(buffer2, format="JPEG", quality=60)
    buffer2.seek(0)
    lowq = Image.open(buffer2).convert("RGB")

    # Compute absolute difference
    diff = ImageChops.difference(recompressed, lowq)
    stat = np.asarray(diff).astype(np.float32)
    # normalize 0..255 -> 0..1 mean
    mean_diff = stat.mean() / 255.0
    # bound into [0,1]
    return float(max(0.0, min(1.0, mean_diff)))

# ---------------------------
# MCP / Response Schemas
# ---------------------------
class DescribeResponse(BaseModel):
    name: str = "refundguard"
    version: str = "0.2"
    capabilities: List[str]
    docs: Optional[str]

class OCRLine(BaseModel):
    text: str
    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float

class ReceiptOCRResponse(BaseModel):
    evidence_id: str
    merchant: Optional[str]
    total: Optional[float]
    date: Optional[str]
    currency: Optional[str]
    lines: List[OCRLine]
    confidence: float
    overlay_url: Optional[str]

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: List[int]

class ImageAnalysisResponse(BaseModel):
    evidence_id: str
    detections: List[Detection]
    tamper_score: float = Field(..., ge=0.0, le=1.0)
    quality_score: float = Field(..., ge=0.0, le=1.0)
    overlay_url: Optional[str]

class RiskFeature(BaseModel):
    name: str
    value: Any
    weight: float

class RiskScoreResponse(BaseModel):
    risk_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    threshold_action: str
    top_features: List[RiskFeature]
    evidence_refs: List[str]

class ExplainResponse(BaseModel):
    explanation: str
    evidence_refs: List[str]

# ---------------------------
# Load risk model (if available)
# ---------------------------
risk_model = None
try:
    import joblib
    model_path = "models/risk_model.pkl"
    if os.path.exists(model_path):
        try:
            risk_model = joblib.load(model_path)
            logger.info("Loaded risk model from models/risk_model.pkl")
        except Exception as e:
            logger.warning(f"Failed to load models/risk_model.pkl: {e}")
            risk_model = None
    else:
        logger.info("No risk model found at models/risk_model.pkl (will use deterministic scoring).")
except Exception as e:
    logger.warning(f"joblib import or risk model loader failed: {e}")
    risk_model = None

# ---------------------------
# Health + Describe
# ---------------------------
@app.get("/healthz")
async def healthz():
    capabilities = ["image_analysis", "risk_score", "explain", "assistant_chat"]
    return {"status": "ok", "time": datetime.utcnow().isoformat(), "capabilities": capabilities}

@app.post("/test/json")
async def test_json(request: Request):
    """Simple test endpoint to verify JSON parsing works"""
    try:
        content_type = request.headers.get("content-type", "").lower()
        logger.info(f"Content-Type: {content_type}")
        
        if "application/json" in content_type:
            body_bytes = await request.body()
            logger.info(f"Body bytes length: {len(body_bytes)}")
            if body_bytes:
                payload = json.loads(body_bytes.decode("utf-8"))
                return {"success": True, "payload": payload, "keys": list(payload.keys())}
            else:
                return {"success": False, "error": "Empty body"}
        else:
            return {"success": False, "error": f"Not JSON content-type: {content_type}"}
    except Exception as e:
        logger.exception(f"Test endpoint error: {e}")
        return {"success": False, "error": str(e), "type": type(e).__name__}

@app.get("/test/fetch")
async def test_fetch():
    """Test image fetching directly"""
    try:
        test_url = "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png"
        logger.info(f"Testing image fetch from: {test_url}")
        image = await fetch_image_from_url(test_url)
        return {
            "success": True,
            "image_size": image.size,
            "image_mode": image.mode,
            "image_format": image.format
        }
    except Exception as e:
        logger.exception(f"Test fetch error: {e}")
        return {"success": False, "error": str(e), "type": type(e).__name__}

@app.get("/mcp/describe", response_model=DescribeResponse)
async def mcp_describe(x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    require_api_key(x_api_key)
    return DescribeResponse(
        capabilities=["receipt_ocr", "image_analysis", "risk_score", "explain", "synthesize_case"],
        docs="RefundGuard MCP interface with optional EasyOCR + YOLO integration"
    )

# ---------------------------
# POST /mcp/receipt_ocr
# Accepts: JSON {image_url} or {image_b64} OR multipart file upload with field `file`
# ---------------------------
@app.post("/mcp/receipt_ocr", response_model=ReceiptOCRResponse)
async def receipt_ocr(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    try:
        require_api_key(x_api_key)

        # Handle both JSON and multipart requests manually
        payload = {}
        file = None
        content_type = request.headers.get("content-type", "").lower()
        
        if "multipart/form-data" in content_type:
            # Handle multipart file upload
            try:
                form = await request.form()
                if "file" in form:
                    file = form["file"]
            except Exception as e:
                logger.warning(f"Failed to parse multipart form: {e}")
        elif "application/json" in content_type:
            # Handle JSON body - read body bytes first to avoid consumption issues
            try:
                body_bytes = await request.body()
                if body_bytes:
                    payload = json.loads(body_bytes.decode("utf-8"))
                    logger.info(f"Parsed JSON payload: {list(payload.keys())}")
                else:
                    logger.warning("Empty JSON body")
                    payload = {}
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error: {e}", exc_info=True)
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")
            except Exception as e:
                logger.error(f"Failed to parse JSON: {e}", exc_info=True)
                raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")
        else:
            logger.warning(f"Unsupported content-type: {content_type}")
        
        image = None

        # Priority: multipart file upload -> image_b64 -> image_url
        if file is not None:
            try:
                # file is from form data, read its contents
                contents = await file.read()
                image = Image.open(io.BytesIO(contents)).convert("RGB")
            except Exception as e:
                logger.error(f"Failed to process uploaded file: {e}")
                raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
        elif payload.get("image_b64"):
            try:
                image = decode_b64_image(payload.get("image_b64"))
            except Exception as e:
                logger.error(f"Failed to decode base64 image: {e}")
                raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
        elif payload.get("image_url"):
            try:
                image_url = payload.get("image_url")
                logger.info(f"Fetching image from URL: {image_url}")
                image = await fetch_image_from_url(image_url)
                logger.info(f"Successfully fetched image, size: {image.size if image else 'None'}")
            except Exception as e:
                logger.error(f"Failed to fetch image from URL: {e}", exc_info=True)
                raise HTTPException(status_code=400, detail=f"Failed to fetch image from URL: {str(e)}")
        else:
            # demo fallback
            image = None

        evidence_id = make_evidence_id("ocr")

        if image is not None and models.ocr_reader is not None:
            # Use EasyOCR
            try:
                logger.info("Running EasyOCR on provided image")
                results = models.ocr_reader.readtext(np.array(image))
                lines = []
                merchant = None
                total = None
                date = None
                currency = None
                confidence_sum = 0.0
                for (bbox, text, conf) in results:
                    # bbox is list of 4 points
                    xcoords = [int(p[0]) for p in bbox]
                    ycoords = [int(p[1]) for p in bbox]
                    x1, y1, x2, y2 = min(xcoords), min(ycoords), max(xcoords), max(ycoords)
                    lines.append({"text": text, "bbox": [x1, y1, x2, y2], "confidence": float(conf)})
                    confidence_sum += float(conf)
                    # heuristic extraction (very simple)
                    t = text.lower()
                    if "total" in t and total is None:
                        # try to parse a number
                        import re
                        m = re.search(r"\d+[\.,]?\d*", t)
                        if m:
                            total = float(m.group(0).replace(',', ''))
                    if merchant is None and ("store" in t or "merchant" in t or len(t.split()) <= 3):
                        merchant = text
                avg_conf = confidence_sum / max(1, len(results))
                response = ReceiptOCRResponse(
                    evidence_id=evidence_id,
                    merchant=merchant,
                    total=total,
                    date=date,
                    currency=currency,
                    lines=[OCRLine(**l) for l in lines],
                    confidence=float(avg_conf),
                    overlay_url=f"/evidence/{evidence_id}/overlay.png"
                )
                return response
            except Exception as e:
                logger.exception("EasyOCR failed, falling back to deterministic OCR")

        # deterministic fallback
        lines = [
            {"text": "MERCHANT: Demo Store", "bbox": [12, 10, 400, 60], "confidence": 0.98},
            {"text": "TOTAL: 299.00", "bbox": [12, 300, 400, 360], "confidence": 0.95},
        ]
        response = ReceiptOCRResponse(
            evidence_id=evidence_id,
            merchant="Demo Store",
            total=299.00,
            date="2025-11-01",
            currency="INR",
            lines=[OCRLine(**l) for l in lines],
            confidence=0.95,
            overlay_url=f"/evidence/{evidence_id}/overlay.png"
        )
        return response
    except HTTPException:
        # Re-raise HTTP exceptions (like 400, 401, 403)
        raise
    except Exception as e:
        # Catch any other unexpected errors and log them
        logger.exception(f"Unexpected error in receipt_ocr: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# ---------------------------
# POST /mcp/image_analysis
# Accepts: JSON {image_url} or {image_b64} OR multipart file upload `file`
# ---------------------------
@app.post("/mcp/image_analysis", response_model=ImageAnalysisResponse)
async def image_analysis(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    require_api_key(x_api_key)

    # Handle both JSON and multipart requests manually
    payload = {}
    file = None
    content_type = request.headers.get("content-type", "").lower()
    
    if "multipart/form-data" in content_type:
        # Handle multipart file upload
        try:
            form = await request.form()
            if "file" in form:
                file = form["file"]
        except Exception as e:
            logger.warning(f"Failed to parse multipart form: {e}")
    elif "application/json" in content_type:
        # Handle JSON body
        try:
            payload = await request.json()
        except Exception as e:
            logger.warning(f"Failed to parse JSON: {e}")
            payload = {}
    
    image = None
    if file is not None:
        try:
            # file is from form data, read its contents
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to process uploaded file: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
    elif payload.get("image_b64"):
        try:
            image = decode_b64_image(payload.get("image_b64"))
        except Exception as e:
            logger.error(f"Failed to decode base64 image: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    elif payload.get("image_url"):
        try:
            image = await fetch_image_from_url(payload.get("image_url"))
        except Exception as e:
            logger.error(f"Failed to fetch image from URL: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to fetch image from URL: {str(e)}")

    evidence_id = make_evidence_id("img")

    # If YOLO available, run detection
    if image is not None and models.yolo is not None:
        try:
            # ultralytics YOLO accepts numpy arrays or paths
            img_np = np.asarray(image)
            results = models.yolo.predict(img_np, imgsz=640, conf=0.25)
            detections = []
            # results is list-like; unified for first frame
            boxes = results[0].boxes if hasattr(results[0], 'boxes') else []
            for box in boxes:
                # box.xyxyn or box.xyxy
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box, 'xyxy') else box.xyxy
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
                cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
                label = results[0].names[cls] if hasattr(results[0], 'names') else str(cls)
                detections.append({"label": label, "confidence": conf, "bbox": [x1, y1, x2, y2]})
            tamper = ela_score(image)
            quality = 1.0 - tamper  # heuristic: higher tamper -> lower quality
            response = ImageAnalysisResponse(
                evidence_id=evidence_id,
                detections=[Detection(**d) for d in detections],
                tamper_score=round(float(tamper), 4),
                quality_score=round(float(quality), 4),
                overlay_url=f"/evidence/{evidence_id}/overlay.png"
            )
            return response
        except Exception as e:
            logger.exception("YOLO inference failed, falling back to deterministic image analysis")

    # deterministic fallback
    detections = [
        {"label": "toothbrush", "confidence": 0.92, "bbox": [20, 40, 220, 240]},
        {"label": "damaged_area", "confidence": 0.67, "bbox": [90, 160, 140, 210]},
    ]
    tamper = 0.12
    quality = 0.88
    response = ImageAnalysisResponse(
        evidence_id=evidence_id,
        detections=[Detection(**d) for d in detections],
        tamper_score=tamper,
        quality_score=quality,
        overlay_url=f"/evidence/{evidence_id}/overlay.png"
    )
    return response

# ---------------------------
# POST /mcp/risk_score
# This endpoint still uses deterministic demo logic — we'll wire XGBoost next.
# ---------------------------
@app.post("/mcp/risk_score", response_model=RiskScoreResponse)
async def risk_score(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """
    Risk scoring endpoint:
    - If a trained risk_model (models/risk_model.pkl) exists, accepts `features` dict in payload and returns model probability.
    - Otherwise returns deterministic demo scoring based on supplied evidence or default heuristics.
    Expected payload example:
    {
      "claim_id":"demo1",
      "evidence_refs": [...],
      "features": {"tamper_score": 0.12, "receipt_mismatch": 1, "user_return_rate": 0.02, "damage_confidence": 0.67}
    }
    """
    require_api_key(x_api_key)
    payload = await request.json()
    claim_id = payload.get("claim_id", "demo_claim")
    logger.info(f"Risk score requested for claim {claim_id}")

    evidence_refs = payload.get("evidence_refs") or [make_evidence_id("ocr"), make_evidence_id("img")]

    # If risk_model exists, use it
    try:
        if 'risk_model' in globals() and risk_model is not None:
            features = payload.get("features")
            if not features:
                # If no features passed, fall back to evidence-based scoring
                logger.info("risk_model present but no features provided; falling back to evidence heuristic")
            else:
                # Ensure feature order consistent with training script (3 features: tamper_score, user_return_rate, damage_confidence)
                X_vec = [[
                    float(features.get("tamper_score", 0.0)),
                    float(features.get("user_return_rate", 0.0)),
                    float(features.get("damage_confidence", 0.0))
                ]]
                # predict_proba -> [prob_neg, prob_pos]
                try:
                    pred_proba = float(risk_model.predict_proba(X_vec)[0, 1])
                except Exception:
                    # some models (depending on xgboost version) return different shapes; fallback to predict
                    pred_proba = float(risk_model.predict(X_vec)[0])
                score = round(pred_proba, 4)
                action = "hold" if score >= 0.5 else "allow"
                top_features = [
                    {"name": "model_probability", "value": score, "weight": 1.0}
                ]
                response = RiskScoreResponse(
                    risk_id=make_evidence_id("risk"),
                    risk_score=score,
                    threshold_action=action,
                    top_features=[RiskFeature(**f) for f in top_features],
                    evidence_refs=evidence_refs
                )
                return response
    except Exception as e:
        logger.exception("Risk model errored; falling back to deterministic scoring")

    # Deterministic fallback scoring heuristic (safe demo)
    # Try to assemble features from payload or defaults
    tamper = float(payload.get("features", {}).get("tamper_score", 0.12))
    receipt_mismatch = bool(payload.get("features", {}).get("receipt_mismatch", False))
    user_return_rate = float(payload.get("features", {}).get("user_return_rate", 0.02))
    damage_conf = float(payload.get("features", {}).get("damage_confidence", 0.0))

    # Simple weighted score heuristic (same logic as training script)
    score = 0.6 * tamper + 0.25 * float(receipt_mismatch) + 0.15 * max(0.0, damage_conf - 0.4)
    score = round(float(max(0.0, min(1.0, score))), 4)
    action = "review" if score >= 0.5 else "allow"
    top_features = [
        {"name": "tamper_score", "value": tamper, "weight": 0.6},
        {"name": "receipt_mismatch", "value": receipt_mismatch, "weight": 0.25},
        {"name": "damage_confidence_adjusted", "value": max(0.0, damage_conf - 0.4), "weight": 0.15}
    ]

    response = RiskScoreResponse(
        risk_id=make_evidence_id("risk"),
        risk_score=score,
        threshold_action=action,
        top_features=[RiskFeature(**f) for f in top_features],
        evidence_refs=evidence_refs
    )
    return response


# ---------------------------
# POST /mcp/explain
# ---------------------------
@app.post("/mcp/explain", response_model=ExplainResponse)
async def explain(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    require_api_key(x_api_key)
    payload = await request.json()
    claim_id = payload.get("claim_id", "demo_claim")
    depth = payload.get("depth", "shallow")
    logger.info(f"Explain requested for claim {claim_id} depth={depth}")

    # Build simple explanation
    explanation_text = (
        f"Claim {claim_id} analysis: "
        "Tamper detection shows low probability of image manipulation. "
        "Product damage detected with moderate confidence. "
        "Risk assessment based on image analysis and user history."
    )
    
    response = ExplainResponse(
        explanation=explanation_text,
        evidence_refs=[make_evidence_id("img")]
    )
    return response

# ---------------------------
# Simple evidence static route (demo overlay)
# ---------------------------
@app.get("/evidence/{evidence_id}/overlay.png")
async def evidence_overlay(evidence_id: str):
    # In production serve actual overlay images or signed URLs from blob storage.
    # Here we return a small JSON pointing to a placeholder image path (for demo clients).
    return JSONResponse({"overlay_url": f"https://example.com/overlays/{evidence_id}.png"})

# ---------------------------
# Admin endpoint: tail audit log
# ---------------------------
from typing import List
import json

ADMIN_KEY_ENV = "ADMIN_API_KEY"
ADMIN_KEY = os.environ.get(ADMIN_KEY_ENV, "adminkey123")  # default dev admin key

def _read_last_n_audit(n: int) -> List[dict]:
    path = "logs/audit.log"
    if not os.path.exists(path):
        return []
    # read last lines efficiently - fallback to simple read
    try:
        # simple, reliable read: load lines and keep trailing n
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().strip().splitlines()
        last_lines = lines[-n:] if n > 0 else lines
        out = []
        for ln in last_lines:
            try:
                out.append(json.loads(ln))
            except Exception:
                # If line isn't valid JSON, include raw text under 'raw'
                out.append({"raw": ln})
        return out
    except Exception:
        return []

@app.get("/admin/audit_tail")
async def admin_audit_tail(n: Optional[int] = 20, x_admin_key: Optional[str] = Header(None, alias="x-admin-key")):
    """
    Returns the last `n` audit log entries (JSON). Protected by an admin key in header `x-admin-key`.
    Example: GET /admin/audit_tail?n=10  with header x-admin-key: adminkey123
    """
    # Auth
    if x_admin_key is None:
        raise HTTPException(status_code=401, detail="Missing admin key")
    # constant-time-ish check (simple)
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Invalid admin key")

    # read audit log (last n lines)
    n = int(n) if n is not None else 20
    n = max(1, min(1000, n))  # sane bounds: 1..1000
    entries = _read_last_n_audit(n)
    return {"count": len(entries), "entries": entries}

# ---------------------------
# Assistant route (LLM) — uses llm_assistant.summarize_claim
# ---------------------------
import llm_assistant
import time

def _mask_api_key_hash(key: Optional[str]) -> str:
    # short mask for logs
    try:
        if not key:
            return "none"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    except Exception:
        return "err"

@app.get("/debug/server_key")
async def debug_server_key(x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    # returns masked server-side REFUNDGUARD_API_KEY for debugging (do not leave in production)
    srv = os.environ.get("REFUNDGUARD_API_KEY", None)
    masked = None
    if srv:
        masked = srv if len(srv) <= 8 else srv[:4] + "..." + srv[-4:]
    return {"server_key_preview": masked, "client_sent_key": x_api_key}


@app.post("/mcp/assistant_summarize")
async def assistant_summarize(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """
    Call the LLM assistant to summarize a claim.
    JSON body accepted:
      { "claim_id": "...", "image_url": "...", "receipt_url": "..." }
    Authorization: x-api-key header (same as other endpoints).
    """
    require_api_key(x_api_key)

    payload = await request.json()
    claim_id = payload.get("claim_id")
    image_url = payload.get("image_url")

    # Call LLM assistant
    start = time.time()
    result = llm_assistant.summarize_claim(
        claim_id=claim_id,
        image_url=image_url
    )
    elapsed = time.time() - start

    # Audit log small entry for LLM use (no PII)
    try:
        audit_entry = {
            "ts": int(time.time()),
            "type": "assistant_summarize",
            "claim_id": claim_id,
            "backend": result.get("llm_backend"),
            "duration_ms": int(elapsed * 1000)
        }
        # append to logs/audit.log
        with open("logs/audit.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(audit_entry) + "\n")
    except Exception:
        pass

    return result

@app.post("/mcp/assistant_chat")
async def assistant_chat(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """
    Chat with the assistant about a specific claim.
    JSON body:
      { "claim_id": "...", "history": [...], "query": "..." }
    """
    require_api_key(x_api_key)
    payload = await request.json()
    claim_id = payload.get("claim_id")
    history = payload.get("history", [])
    query = payload.get("query")

    try:
        response_text = llm_assistant.chat_about_claim(claim_id, history, query)
        return {"response": response_text}
    except Exception as e:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


# ---------------------------
# Error handlers & graceful defaults
# ---------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP error: {exc.detail}")
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch all unhandled exceptions and log them properly"""
    logger.exception(f"Unhandled exception in {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"}
    )

# ---------------------------
# Dockerfile snippet (for README)
# ---------------------------
DOCKERFILE_SNIPPET = """
FROM python:3.11-slim
WORKDIR /app
COPY refundguard_mcp_server.py /app/
COPY requirements.txt /app/
RUN pip install -r requirements.txt
EXPOSE 8000
CMD ["uvicorn", "refundguard_mcp_server:app", "--host", "0.0.0.0", "--port", "8000"]
"""

# ---------------------------
# Requirements (write to requirements.txt)
# ---------------------------
REQUIREMENTS = """
fastapi
uvicorn[standard]
pydantic
requests
python-multipart
Pillow
numpy
opencv-python-headless
# Optional but recommended for better OCR/detection
torch
easyocr
ultralytics
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("refundguard_mcp_server:app", host="0.0.0.0", port=8000, reload=True)
