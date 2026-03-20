# 👁️ Multimodal Video RAG — Temporal AI Search

Search any video using **plain English** — no manual scrubbing, no timestamps, no labels.

> *"show me a person falling"* → returns the exact seconds in the video where it happens.

---

## How it works

```
MP4  ──►  sample 1 frame / sec
                │
                ▼
         CLIP image encoder  ──►  512-dim vector per frame
                                          │
                                   ChromaDB (cosine)
                                          │
 "a person falling" ──► CLIP text encoder ──► cosine search ──► matched timestamps
                                          │
                              Groq / Llama-4 Scout Vision
                                   (auto summary)
```

| Component | Role |
|-----------|------|
| **CLIP** (`openai/clip-vit-base-patch32`) | Shared image + text embedding space |
| **ChromaDB** (in-memory) | Fast cosine-similarity vector search |
| **Groq Llama-4 Scout Vision** | Auto-generates a natural-language summary of the video |
| **Gradio** | Clean browser UI |

---

## Project structure

```
.
├── app.py                        # Gradio web app (run this locally)
├── Multimodal_Video_RAG.ipynb    # Step-by-step notebook (Colab / Jupyter)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1 · Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-video-rag.git
cd multimodal-video-rag
pip install -r requirements.txt
```

### 2 · Set your Groq API key

```bash
export GROQ_API_KEY=gsk_...
```

Get a free key at [console.groq.com](https://console.groq.com/).

### 3 · Run the app

```bash
python app.py
```

Open **http://localhost:7860** in your browser.

> **Want a temporary public URL?**  
> Change `share=False` → `share=True` in the last line of `app.py`.

---

## Using the app

| Step | What to do |
|------|------------|
| **1** | Paste your Groq API key (or skip if env-var is set) |
| **2** | Upload an MP4 file and click **Process & Summarise** |
| **3** | Read the AI-generated summary |
| **4** | Type a natural-language query and click **Search** |
| **5** | Matched frames appear with timestamps and confidence scores |

---

## Notebook walkthrough

Open `Multimodal_Video_RAG.ipynb` in Jupyter or Google Colab for a fully commented, cell-by-cell walkthrough covering:

- CLIP model loading
- Frame extraction & embedding
- ChromaDB vector indexing
- Groq Vision summary
- Semantic search
- Visualisation
- Precision@K evaluation

---

## Requirements

- Python 3.9 +
- A free [Groq API key](https://console.groq.com/)
- A short MP4 video to test with

GPU is auto-detected and used if available; CPU works fine for short clips.

---

## License

MIT
