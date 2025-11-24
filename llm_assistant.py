"""
llm_assistant.py

Small assistant that calls RefundGuard MCP endpoints to gather evidence for a claim
and then uses an LLM to produce a short, grounded summary + recommendation.

Backends (try in this order):
  1) Ollama local CLI (no key required) -> recommended for free/local usage
  2) Groq API (requires env GROQ_API_KEY)
  3) Hugging Face Inference API (requires env HF_API_KEY)

Usage (CLI):
  python llm_assistant.py --claim_id demo1
  python llm_assistant.py --image_url "https://..."

You can also import the module and call `summarize_claim(...)` from other code.
"""
import os
import json
import subprocess
import requests
import argparse
from typing import Optional, Dict, Any

MCP_URL = os.environ.get("REFUNDGUARD_API_URL", "http://127.0.0.1:8000")
API_KEY = os.environ.get("REFUNDGUARD_API_KEY", "dev-demo-key")

GROQ_KEY = os.environ.get("GROQ_API_KEY")
HF_KEY = os.environ.get("HF_API_KEY")
OLLAMA_CMD = "ollama"  # must be in PATH if using Ollama

HEADERS = {"x-api-key": API_KEY}

# ------------------------
# Helper: call MCP endpoints
# ------------------------
def call_mcp_image_analysis(image_url: Optional[str]=None, image_b64: Optional[str]=None) -> dict:
    payload = {}
    if image_b64:
        payload["image_b64"] = image_b64
    elif image_url:
        payload["image_url"] = image_url
    resp = requests.post(f"{MCP_URL}/mcp/image_analysis", json=payload, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()

def call_mcp_risk_score(features: dict, claim_id: str="cli_claim") -> dict:
    payload = {"claim_id": claim_id, "features": features}
    resp = requests.post(f"{MCP_URL}/mcp/risk_score", json=payload, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()

def call_mcp_explain(claim_id: str="cli_claim", depth: str="shallow") -> dict:
    payload = {"claim_id": claim_id, "depth": depth}
    resp = requests.post(f"{MCP_URL}/mcp/explain", json=payload, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()

# ------------------------
# LLM backends
# ------------------------
def call_ollama(prompt: str, model: str = "llama2") -> str:
    """
    Use local Ollama CLI if present. This calls: `ollama run <model> "<prompt>"`
    Requires Ollama installed and the model available locally (or will download).
    """
    cmd = [OLLAMA_CMD, "run", model, prompt]
    try:
        # Enforce utf-8 encoding to avoid Windows UnicodeDecodeError
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', check=True)
        return proc.stdout.strip()
    except FileNotFoundError:
        raise RuntimeError("Ollama CLI not found in PATH. Install from https://ollama.com/download")
    except subprocess.CalledProcessError as e:
        # Return stderr with context
        raise RuntimeError(f"Ollama error: {e.stderr.strip() or e.stdout.strip()}")

def call_groq(prompt: str, model: str = "llama3-8b-8192") -> str:
    """
    Call Groq (cloud) inference using OpenAI-compatible endpoint.
    Requires env GROQ_API_KEY.
    """
    if not GROQ_KEY:
        raise RuntimeError("GROQ_API_KEY not set")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7
    }
    r = requests.post(url, headers=headers, json=body, timeout=30)
    r.raise_for_status()
    j = r.json()
    return j["choices"][0]["message"]["content"]

def call_hf_inference(prompt: str, model: str = "gpt2") -> str:
    """
    Use Hugging Face Inference API if HF_KEY present.
    Note: free tier may have limits; see HF docs. Provide HF_KEY in env if you want this path.
    """
    if not HF_KEY:
        raise RuntimeError("HF_API_KEY not set")
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {HF_KEY}"}
    data = {"inputs": prompt, "options": {"wait_for_model": True, "use_cache": False}}
    r = requests.post(url, headers=headers, json=data, timeout=60)
    r.raise_for_status()
    # HF returns either text or an array of generated tokens; handle both
    j = r.json()
    if isinstance(j, list) and "generated_text" in j[0]:
        return j[0]["generated_text"]
    if isinstance(j, dict) and "generated_text" in j:
        return j["generated_text"]
    # fallback: stringify
    return json.dumps(j)

def choose_and_call_llm(prompt: str) -> Dict[str, Any]:
    """
    Choose the best available LLM backend and return a dict {backend, raw_output}.
    Preference: Ollama -> Groq -> HuggingFace
    """
    errors = []

    # 1) Ollama
    try:
        # try simple ollama command: prefer a commonly available model name
        for candidate in ["llama3.2", "llama3", "llama2", "gpt-4o-mini", "openassistant"]:
            try:
                out = call_ollama(prompt, model=candidate)
                return {"backend": f"ollama:{candidate}", "raw": out}
            except Exception:
                continue
        errors.append("Ollama: No matching model found or CLI failed")
    except Exception as e:
        errors.append(f"Ollama: {str(e)}")

    # 2) Groq (cloud) if key present
    if GROQ_KEY:
        try:
            out = call_groq(prompt)
            return {"backend": "groq", "raw": out}
        except Exception as e:
            errors.append(f"Groq: {str(e)}")
    else:
        errors.append("Groq: Key not set")

    # 3) HuggingFace if key present
    if HF_KEY:
        try:
            out = call_hf_inference(prompt, model="dolly-v2")  # example; pick model as desired
            return {"backend": "huggingface", "raw": out}
        except Exception as e:
            errors.append(f"HuggingFace: {str(e)}")
    else:
        errors.append("HuggingFace: Key not set")

    raise RuntimeError(f"No LLM backend available. Errors: {'; '.join(errors)}")

# ------------------------
# Prompt engineering: create compact, grounded prompt
# ------------------------
def build_prompt(evidence: dict) -> str:
    """
    evidence: dict with keys:
      - image: {detections, tamper_score, quality_score}
      - risk: {risk_score, top_features, threshold_action}
      - explain: {bullets}
    The prompt asks for a short summary and a recommended action.
    """
    parts = []
    parts.append("You are a risk triage assistant for an ecommerce refund system. Use only the evidence below to produce:")
    parts.append("1) a 1-2 sentence concise grounded summary (what is the main reason this claim is suspicious or not),")
    parts.append("2) a single-word recommendation: ALLOW, HOLD, ESCALATE.")
    parts.append("")
    parts.append("EVIDENCE:")
    # Image
    im = evidence.get("image") or {}
    detection_strs = [f"{d.get('label')}({d.get('confidence', 0):.2f})" for d in im.get('detections', [])[:5]]
    parts.append(f"- Detections: {', '.join(detection_strs)}")
    parts.append(f"- Tamper score: {im.get('tamper_score')} ; quality_score: {im.get('quality_score')}")
    # Risk
    r = evidence.get("risk") or {}
    parts.append(f"- Risk model score: {r.get('risk_score')} ; action_hint: {r.get('threshold_action')}")
    # Explain bullets
    ex = evidence.get("explain") or {}
    bullets = ex.get("bullets") or []
    if bullets:
        parts.append("- Explain bullets:")
        for b in bullets[:5]:
            parts.append(f"  * {b}")
    parts.append("")
    parts.append("IMPORTANT: Do NOT hallucinate. Base summary on the evidence above. Output JSON with keys: summary, recommendation.")
    prompt = "\n".join(parts)
    return prompt

# ------------------------
# High-level orchestration
# ------------------------
def summarize_claim(claim_id: Optional[str]=None, image_url: Optional[str]=None) -> dict:
    """
    Gather evidence from MCP and call LLM to summarize.
    If claim_id is provided, we try to use explain endpoint as well.
    """
    evidence = {}
    
    try:
        if image_url:
            evidence["image"] = call_mcp_image_analysis(image_url=image_url)
    except Exception as e:
        evidence["image_error"] = str(e)

    # assemble quick features (tamper + first detection)
    features = {}
    if evidence.get("image"):
        features["tamper_score"] = float(evidence["image"].get("tamper_score", 0.0))
        # damage_confidence heuristic
        damage_conf = 0.0
        for d in evidence["image"].get("detections", []):
            if d.get("label", "").lower().startswith("damag") or "damage" in d.get("label","").lower():
                damage_conf = max(damage_conf, float(d.get("confidence", 0.0)))
        features["damage_confidence"] = damage_conf
    
    features["receipt_mismatch"] = 0
    features.setdefault("user_return_rate", 0.02)

    # get risk score (model)
    try:
        evidence["risk"] = call_mcp_risk_score(features=features, claim_id=(claim_id or "cli"))
    except Exception as e:
        evidence["risk_error"] = str(e)

    # try explain endpoint if claim_id present
    if claim_id:
        try:
            evidence["explain"] = call_mcp_explain(claim_id=claim_id, depth="shallow")
        except Exception as e:
            evidence["explain_error"] = str(e)

    prompt = build_prompt(evidence)
    # call LLM
    llm_result = choose_and_call_llm(prompt)
    # Try to parse JSON output from model (best-effort)
    parsed = {"summary": None, "recommendation": None}
    raw = llm_result.get("raw", "")
    try:
        # models often return plain text; try to find JSON in output
        if raw.strip().startswith("{"):
            parsed_json = json.loads(raw)
            parsed["summary"] = parsed_json.get("summary") or parsed_json.get("summary_text") or parsed_json.get("text")
            parsed["recommendation"] = parsed_json.get("recommendation") or parsed_json.get("action") or parsed_json.get("recommend")
        else:
            # fallback: naive split by newline to find "RECOMMENDATION: ..." line
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            rec = None
            for ln in lines[::-1]:
                if any(k in ln.upper() for k in ["ALLOW","HOLD","ESCALATE","RECOMMEND"]):
                    rec = ln
                    break
            parsed["summary"] = lines[0] if lines else raw[:200]
            parsed["recommendation"] = rec or (evidence.get("risk",{}).get("threshold_action") if evidence.get("risk") else None)
    except Exception:
        parsed["summary"] = raw[:300]
    return parsed

def chat_about_claim(claim_id: str, history: list, query: str) -> str:
    """
    Simple chat function that maintains context about a claim.
    In a real app, we'd fetch the claim evidence from a DB.
    Here, we'll just ask the LLM to be a helpful assistant, assuming the user provides context or we mock it.
    For better context, we should ideally re-fetch the evidence for 'claim_id' here.
    """
    # 1. Re-fetch evidence (mocked or real)
    # For this demo, we'll just say "I have the evidence for claim {claim_id}"
    # In a real implementation, call call_mcp_risk_score or similar to get the state.
    
    evidence_summary = "Evidence: [Tamper Score: Low, Risk: Medium]"
    
    # 2. Build prompt with history
    # history is list of [user_msg, bot_msg]
    
    system_prompt = f"""You are a helpful RefundGuard assistant. 
You are discussing claim ID: {claim_id}.
Current Evidence Summary: {evidence_summary}
User asks: {query}

Answer the user's question based on the evidence. Be concise and professional.
"""
    
    # 3. Call LLM
    # We can reuse choose_and_call_llm
    try:
        res = choose_and_call_llm(system_prompt)
        return res.get("raw", "I'm sorry, I couldn't generate a response.")
    except Exception as e:
        return f"Error generating response: {str(e)}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim_id", type=str, help="Optional claim id for explain endpoint")
    parser.add_argument("--image_url", type=str, help="Product image URL")
    args = parser.parse_args()
    res = summarize_claim(claim_id=args.claim_id, image_url=args.image_url)
    print(json.dumps(res, indent=2))