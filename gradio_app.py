# gradio_app.py
# Simple Gradio front-end that calls local MCP endpoints.
# Run: python gradio_app.py
import gradio as gr
import requests
import base64
import json
import os
import io
from PIL import Image
import numpy as np

API_URL = os.environ.get("REFUNDGUARD_API_URL", "http://127.0.0.1:8000")
API_KEY = os.environ.get("REFUNDGUARD_API_KEY", "dev-demo-key")
HEADERS = {"x-api-key": API_KEY}

def normalize_image_for_save(img):
    """
    Ensure the image is a PIL.Image.Image that we can .save() to bytes.
    """
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        if img.dtype == np.float32 or img.dtype == np.float64:
            arr = (np.clip(img, 0.0, 1.0) * 255.0).astype("uint8")
        else:
            arr = img
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        if arr.shape[2] == 4:
            return Image.fromarray(arr).convert("RGB")
        return Image.fromarray(arr)
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    try:
        return Image.fromarray(np.asarray(img)).convert("RGB")
    except Exception:
        return None

def image_to_b64pil(img):
    pil = normalize_image_for_save(img)
    if pil is None:
        return None
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def call_image_analysis(image):
    if image is None:
        return "No image", "[]", 0.0
    b64 = image_to_b64pil(image)
    if b64 is None:
        return "Unable to process image", "[]", 0.0
    payload = {"image_b64": b64}
    resp = requests.post(f"{API_URL}/mcp/image_analysis", json=payload, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    d = resp.json()
    dets = d.get("detections", [])
    det_text = json.dumps(dets, indent=2)
    tamper = d.get("tamper_score", 0.0)
    return det_text, det_text, tamper

with gr.Blocks(title="RefundGuard Demo") as demo:
    gr.Markdown("# RefundGuard — quick demo")
    with gr.Row():
        with gr.Column():
            inp_image = gr.Image(label="Product image (photo)") 
            btn = gr.Button("Analyze claim")
        with gr.Column():
            det_out = gr.Textbox(label="Detections / Tamper", lines=8)
            risk_out = gr.JSON(label="Risk model output")

    def on_analyze(product_img):
        try:
            # Normalize & base64 encode images (if present)
            p_b64 = image_to_b64pil(product_img) if product_img is not None else None

            det_text = "No image"
            tamper = 0.0
            if p_b64:
                r2 = requests.post(f"{API_URL}/mcp/image_analysis", json={"image_b64": p_b64}, headers=HEADERS, timeout=30)
                r2.raise_for_status()
                img_json = r2.json()
                det_text = json.dumps(img_json.get("detections", []), indent=2)
                tamper = img_json.get("tamper_score", 0.0)

            # Build features and call risk_score
            features = {
                "tamper_score": tamper,
                "receipt_mismatch": 0, # Removed feature, set to 0
                "user_return_rate": 0.02,
                "damage_confidence": 0.7 if "damaged_area" in det_text else 0.05
            }
            assistant_call = requests.post(f"{API_URL}/mcp/risk_score", json={"claim_id":"gradio_tmp","features":features}, headers=HEADERS, timeout=30)
            assistant_call.raise_for_status()
            risk_json = assistant_call.json()

            # Now call assistant route
            assist_resp = requests.post(f"{API_URL}/mcp/assistant_summarize", json={"claim_id":"gradio_tmp", "image_url": None}, headers=HEADERS, timeout=120)
            assist_resp.raise_for_status()
            assist_json = assist_resp.json()

            return det_text, assist_json
        except Exception as e:
            return f"Error: {e}", {"error": str(e)}

    btn.click(on_analyze, inputs=[inp_image], outputs=[det_out, risk_out])

    # --- Chat Tab ---
    with gr.Tab("Chat with Assistant"):
        gr.Markdown("### Ask questions about the claim")
        chatbot = gr.Chatbot(label="Assistant Conversation")
        msg = gr.Textbox(label="Your Question")
        clear = gr.Button("Clear")

        def user(user_message, history):
            return "", history + [[user_message, None]]

        def bot(history):
            user_message = history[-1][0]
            # Call MCP chat endpoint
            try:
                payload = {
                    "claim_id": "gradio_demo",
                    "history": [], # simplified for demo
                    "query": user_message
                }
                resp = requests.post(f"{API_URL}/mcp/assistant_chat", json=payload, headers=HEADERS, timeout=60)
                resp.raise_for_status()
                bot_message = resp.json().get("response", "No response")
            except Exception as e:
                bot_message = f"Error: {e}"
            
            history[-1][1] = bot_message
            return history

        msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
            bot, chatbot, chatbot
        )
        clear.click(lambda: None, None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
