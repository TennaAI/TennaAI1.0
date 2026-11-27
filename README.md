# ⚡ Tenna-1.0 Turbo

**Tenna-1.0 Turbo** is a lightweight, CPU-optimized causal word-level Transformer built from scratch in PyTorch and Streamlit. It harvests live Wikipedia articles, converges to low loss in 30 seconds without a GPU, features self-healing checkpoints, and generates text locally with real-time temperature and top-k controls.

---

## ✨ Highlights
* **30-Second CPU Training:** Reaches low cross-entropy loss (~1.1–2.0) in under half a minute using a streamlined 2-layer, 128-dimensional architecture with weight-tied embeddings and a OneCycle learning rate schedule.
* **Live Corpus Harvesting:** Automatically fetches and tokenizes fresh articles from English and Simple Wikipedia APIs.
* **Self-Healing Checkpoints:** Built-in architecture fingerprinting automatically clears and rebuilds outdated `.pth` weights and `.json` vocabularies if model settings change.
* **Interactive Generation UI:** Browser-based chat interface with real-time sliders for temperature (creativity), top-k sampling, and max word length.

---

## 🛠️ Requirements
* **Python:** Python 3.10 or newer *(tested on Python 3.15)*
* **Libraries:** `torch` (CPU or CUDA build), `streamlit`, and `requests`
* **Hardware:** Standard CPU (no dedicated GPU required) and an internet connection for fetching initial Wikipedia training text

---

## 🚀 Quickstart

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/TennaAI/TennaAI1.0.git](https://github.com/TennaAI/TennaAI1.0.git)
   cd TennaAI1.0
