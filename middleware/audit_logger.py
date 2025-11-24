# middleware/audit_logger.py
import time
import json
import hashlib
from fastapi import Request

AUDIT_LOG = "logs/audit.log"

def safe_key_hash(key: str) -> str:
    if not key:
        return "none"
    try:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    except Exception:
        return "hasherr"

async def audit_middleware(request: Request, call_next):
    start = time.time()
    x_api_key = request.headers.get("x-api-key")
    key_hash = safe_key_hash(x_api_key)

    try:
        response = await call_next(request)
        status = getattr(response, "status_code", 200)
    except Exception as exc:
        status = 500
        raise
    finally:
        elapsed = time.time() - start
        entry = {
            "ts": int(time.time()),
            "path": str(request.url.path),
            "method": str(request.method),
            "api_key_hash": key_hash,
            "status": int(status),
            "latency_s": round(elapsed, 4)
        }
        # best-effort append (do not crash on logging failure)
        try:
            with open(AUDIT_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    return response
