"""
Multimodal Video RAG — Temporal AI Search
==========================================
Run locally:
    pip install -r requirements.txt
    python app.py

Then open http://localhost:7860 in your browser.
Set your Groq API key either:
  - As the environment variable:  export GROQ_API_KEY=gsk_...
  - Or paste it directly into the UI when the app loads.
"""

import os
import io
import base64

import cv2
import numpy as np
import torch
import chromadb
import matplotlib
matplotlib.use("Agg")                       # headless – no display required
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from groq import Groq

# ──────────────────────────────────────────────────────────────────────────────
# 1.  One-time model / DB initialisation
# ──────────────────────────────────────────────────────────────────────────────

print("🚀  Loading CLIP model …")
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID   = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
clip_proc  = CLIPProcessor.from_pretrained(MODEL_ID)
print(f"✅  CLIP ready on {DEVICE}")

chroma_client = chromadb.Client()
_collection_name = "video_memory"

def _fresh_collection():
    try:
        chroma_client.delete_collection(_collection_name)
    except Exception:
        pass
    return chroma_client.create_collection(
        _collection_name, metadata={"hnsw:space": "cosine"}
    )

collection = _fresh_collection()

# ──────────────────────────────────────────────────────────────────────────────
# 2.  Embedding helpers
# ──────────────────────────────────────────────────────────────────────────────

def embed_image(pil_image: Image.Image) -> list[float]:
    inputs = clip_proc(
        text=["dummy"], images=pil_image,
        return_tensors="pt", padding=True,
    ).to(DEVICE)
    with torch.no_grad():
        v = clip_model(**inputs).image_embeds
    v = v / v.norm(p=2, dim=-1, keepdim=True)
    return v.cpu().numpy().flatten().tolist()


def embed_text(query: str) -> list[float]:
    dummy = Image.new("RGB", (224, 224), color="black")
    inputs = clip_proc(
        text=[query], images=dummy,
        return_tensors="pt", padding=True,
    ).to(DEVICE)
    with torch.no_grad():
        v = clip_model(**inputs).text_embeds
    v = v / v.norm(p=2, dim=-1, keepdim=True)
    return v.cpu().numpy().flatten().tolist()

# ──────────────────────────────────────────────────────────────────────────────
# 3.  Core pipeline
# ──────────────────────────────────────────────────────────────────────────────

def process_video(video_path: str, api_key: str):
    """
    Step 1 — Index every frame (1 FPS) into ChromaDB,
              then call Groq Vision for an auto summary.
    Returns: (summary_text, status_text)
    """
    global collection

    if not video_path:
        return "⚠️  Upload a video first.", ""

    api_key = (api_key or "").strip() or os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return (
            "⚠️  No Groq API key found.\n"
            "Paste your key in the box above, or set the GROQ_API_KEY environment variable.",
            "",
        )

    # ── 3a. Extract & embed frames ──────────────────────────────────────────
    collection = _fresh_collection()
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    skip  = max(int(fps), 1)           # 1 frame per second
    frame_no = 0
    ids, vecs, metas = [], [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % skip == 0:
            ts  = round(frame_no / fps, 2)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ids.append(f"f_{ts}")
            vecs.append(embed_image(img))
            metas.append({"timestamp": ts})
        frame_no += 1

    total_frames = frame_no
    cap.release()

    if not ids:
        return "❌  Could not read frames from the video.", ""

    collection.add(ids=ids, embeddings=vecs, metadatas=metas)
    n = collection.count()

    # ── 3b. Auto-summary via Groq Vision (4 evenly-spaced frames) ───────────
    cap  = cv2.VideoCapture(video_path)
    step = max(total_frames // 4, 1)
    b64_frames = []
    for i in range(4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ok, frame = cap.read()
        if ok:
            _, buf = cv2.imencode(".jpg", cv2.resize(frame, (512, 512)))
            b64_frames.append(base64.b64encode(buf).decode())
    cap.release()

    content = [
        {
            "type": "text",
            "text": (
                "You are a professional CCTV security analyst. "
                "These are sequential frames from a surveillance clip. "
                "Describe the setting, subjects, and events concisely and factually."
            ),
        }
    ] + [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}}
        for f in b64_frames
    ]

    try:
        resp = Groq(api_key=api_key).chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[{"role": "user", "content": content}],
            temperature=0.2,
            max_tokens=350,
        )
        summary = resp.choices[0].message.content
    except Exception as exc:
        summary = f"Summary unavailable — {exc}"

    return summary, f"✅  Indexed {n} frames into vector memory."


def search_video(video_path: str, query: str, threshold: float):
    """
    Step 2 — Embed the text query, find the closest frames,
              render matched frames into a single image.
    Returns: (PIL.Image, status_text)
    """

    def _msg_image(text: str) -> Image.Image:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, text, ha="center", va="center",
                fontsize=13, wrap=True, color="#333")
        ax.set_facecolor("#f8f8f8")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).copy()

    if not query.strip():
        return _msg_image("Enter a search query below ↓"), "⚠️  Empty query."
    if collection.count() == 0:
        return _msg_image("Process a video first (Step 1)"), "⚠️  No video in memory."

    raw = collection.query(
        query_embeddings=[embed_text(query)],
        n_results=min(3, collection.count()),
    )

    hits = [
        i for i in range(len(raw["ids"][0]))
        if (1 - raw["distances"][0][i]) * 100 >= threshold
    ]

    if not hits:
        return (
            _msg_image(f'No frames matched "{query}" above {threshold:.0f}% confidence.'),
            f"⚠️  No results above {threshold:.0f}% — try lowering the threshold.",
        )

    ncols = len(hits)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    cap = cv2.VideoCapture(video_path)
    for col, hi in enumerate(hits):
        ts  = raw["metadatas"][0][hi]["timestamp"]
        sim = (1 - raw["distances"][0][hi]) * 100
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ok, frame = cap.read()
        if ok:
            axes[col].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axes[col].axis("off")
        axes[col].set_title(
            f"Rank {col + 1}  ·  {ts}s\n{sim:.1f}% confidence",
            fontsize=11, fontweight="bold",
        )
    cap.release()
    fig.suptitle(f'Search: "{query}"', fontsize=13, y=1.02)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy(), f"🎯  {ncols} match(es) found above {threshold:.0f}% confidence."

# ──────────────────────────────────────────────────────────────────────────────
# 4.  Gradio UI
# ──────────────────────────────────────────────────────────────────────────────

CSS = """
#title    { text-align: center; }
#subtitle { text-align: center; color: #555; margin-top: -10px; }
.step-hdr { font-size: 1.1rem; font-weight: 700; margin-bottom: 6px; }
"""

with gr.Blocks(css=CSS, title="Temporal Video RAG") as demo:

    gr.Markdown("# 👁️ Temporal Video RAG Engine", elem_id="title")
    gr.Markdown(
        "Upload any MP4, let AI summarise it, then **search the timeline with natural language**.",
        elem_id="subtitle",
    )

    # ── API key ──────────────────────────────────────────────────────────────
    with gr.Accordion("🔑  Groq API Key", open=True):
        api_key_box = gr.Textbox(
            label="",
            placeholder="gsk_…  (leave blank if GROQ_API_KEY env-var is set)",
            type="password",
            show_label=False,
        )

    gr.Markdown("---")

    # ── Step 1 ───────────────────────────────────────────────────────────────
    gr.Markdown("### Step 1 · Upload & Process Video", elem_classes="step-hdr")
    with gr.Row():
        with gr.Column(scale=1):
            video_in    = gr.Video(label="MP4 footage")
            process_btn = gr.Button("🧠  Process & Summarise", variant="primary")
            status_out  = gr.Textbox(label="Status", interactive=False, lines=1)
        with gr.Column(scale=2):
            summary_out = gr.Textbox(
                label="AI-Generated Video Summary",
                interactive=False, lines=9,
            )

    gr.Markdown("---")

    # ── Step 2 ───────────────────────────────────────────────────────────────
    gr.Markdown("### Step 2 · Semantic Timeline Search", elem_classes="step-hdr")
    with gr.Row():
        with gr.Column(scale=1):
            query_box   = gr.Textbox(
                label="Natural-language query",
                placeholder="e.g. a person falling to the floor",
            )
            threshold   = gr.Slider(
                5, 50, value=22, step=1,
                label="Confidence threshold (%)",
            )
            search_btn  = gr.Button("🔍  Search", variant="secondary")
            search_stat = gr.Textbox(label="Search status", interactive=False, lines=1)
        with gr.Column(scale=2):
            result_img  = gr.Image(label="Matched frames", type="pil", height=380)

    gr.Markdown(
        "---\n*Powered by "
        "[CLIP](https://huggingface.co/openai/clip-vit-base-patch32) · "
        "[ChromaDB](https://www.trychroma.com/) · "
        "[Groq / Llama-4 Scout Vision](https://console.groq.com/)*"
    )

    # ── Event wiring ─────────────────────────────────────────────────────────
    process_btn.click(
        fn=process_video,
        inputs=[video_in, api_key_box],
        outputs=[summary_out, status_out],
    )
    search_btn.click(
        fn=search_video,
        inputs=[video_in, query_box, threshold],
        outputs=[result_img, search_stat],
    )

# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,        # set True for a temporary public URL
    )
