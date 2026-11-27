import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import time
import requests
import math
import os
import re
import json
import warnings

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. PAGE CONFIG & HARDWARE SETUP
# ==============================================================================
st.set_page_config(page_title="Tenna-1.0 Turbo", page_icon="⚡", layout="centered")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_FILE = "tenna_turbo_weights.pth"
VOCAB_FILE = "tenna_vocab.json"
LEGACY_FILES = ["tenna_weights.pth", "godly_word_transformer.pth"]

# Architecture fingerprint: if any dimension changes, old .pth & .json auto-clear
MODEL_SIGNATURE = "v1.2-turbo-128d-2L-seq32"
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
SEQ_LENGTH = 32

# ==============================================================================
# 2. AUTOMATIC FILE SYNC, CLEANUP & VOCABULARY HELPERS
# ==============================================================================
def tokenize(text):
    return re.findall(r'\w+|[^\w\s]', text)

def clear_model_files():
    removed = False
    for fpath in [WEIGHTS_FILE, VOCAB_FILE] + LEGACY_FILES:
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
                removed = True
            except OSError:
                pass
    return removed

def fetch_wikipedia_corpus():
    endpoints = [
        "https://en.wikipedia.org/w/api.php?action=query&generator=random&grnnamespace=0&grnlimit=10&prop=extracts&exintro&explaintext&format=json",
        "https://simple.wikipedia.org/w/api.php?action=query&generator=random&grnnamespace=0&grnlimit=10&prop=extracts&exintro&explaintext&format=json",
    ]
    corpus_texts = []
    for _ in range(2):
        for url in endpoints:
            try:
                res = requests.get(url, headers={"User-Agent": "TennaTransformer/1.2"}, timeout=5)
                pages = res.json().get("query", {}).get("pages", {})
                for p in pages.values():
                    txt = p.get("extract", "")
                    if len(txt) > 200:
                        corpus_texts.append(txt)
            except Exception:
                pass
    raw_corpus = " ".join(corpus_texts)
    if len(raw_corpus) < 4000:
        raw_corpus = "Artificial intelligence and machine learning are core computer science fields. " * 1200
    return raw_corpus

def build_or_load_vocab():
    auto_cleaned = False

    # 1. Remove any legacy checkpoints from older script versions
    for legacy in LEGACY_FILES:
        if os.path.exists(legacy):
            try:
                os.remove(legacy)
                auto_cleaned = True
            except OSError:
                pass

    # 2. If weights exist without a vocab file, weights are orphaned -> clear both
    if os.path.exists(WEIGHTS_FILE) and not os.path.exists(VOCAB_FILE):
        clear_model_files()
        auto_cleaned = True

    # 3. Validate existing vocab JSON & architecture signature
    if os.path.exists(VOCAB_FILE):
        try:
            with open(VOCAB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Must be a dict matching the current MODEL_SIGNATURE
            if not isinstance(data, dict) or data.get("signature") != MODEL_SIGNATURE or "vocab" not in data:
                clear_model_files()
                auto_cleaned = True
            else:
                vocab = data["vocab"]
                stoi = {word: i for i, word in enumerate(vocab)}
                itos = {i: word for i, word in enumerate(vocab)}
                return vocab, stoi, itos, None, auto_cleaned
        except Exception:
            clear_model_files()
            auto_cleaned = True

    # 4. Build fresh vocabulary + save with signature
    raw_corpus = fetch_wikipedia_corpus()
    tokens = tokenize(raw_corpus)
    vocab = sorted(list(set(tokens)))
    if PAD_TOKEN not in vocab:
        vocab.insert(0, PAD_TOKEN)
    if UNK_TOKEN not in vocab:
        vocab.insert(1, UNK_TOKEN)

    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump({"signature": MODEL_SIGNATURE, "vocab": vocab}, f)

    stoi = {word: i for i, word in enumerate(vocab)}
    itos = {i: word for i, word in enumerate(vocab)}
    return vocab, stoi, itos, raw_corpus, auto_cleaned

def encode(text, stoi):
    return [stoi.get(w, stoi[UNK_TOKEN]) for w in tokenize(text)]

# ==============================================================================
# 3. TURBO WORD-LEVEL TRANSFORMER (WEIGHT-TIED FOR FAST CONVERGENCE)
# ==============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class WordTransformer(nn.Module):
    def __init__(self, vocab_size, pad_idx, embed_dim=128, num_heads=4, hidden_dim=512, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_encoder = PositionalEncoding(embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=0.05,
            activation="gelu",
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, vocab_size, bias=False)
        self.fc.weight = self.embedding.weight
        self.embed_dim = embed_dim

    def forward(self, x):
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device), diagonal=1).bool()
        embedded = self.embedding(x) * math.sqrt(self.embed_dim)
        return self.fc(self.transformer_encoder(self.pos_encoder(embedded), mask=mask, is_causal=True))

@st.cache_resource
def load_model_system():
    torch.manual_seed(42)
    vocab, stoi, itos, raw_corpus, auto_cleaned = build_or_load_vocab()
    vocab_size = len(vocab)
    model = WordTransformer(vocab_size, pad_idx=stoi[PAD_TOKEN]).to(DEVICE)

    is_trained = False
    if os.path.exists(WEIGHTS_FILE):
        try:
            state_dict = torch.load(WEIGHTS_FILE, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state_dict)
            is_trained = True
        except (RuntimeError, Exception):
            # Weights don't match model/vocab -> wipe both .pth and .json and rebuild cleanly
            clear_model_files()
            vocab, stoi, itos, raw_corpus, _ = build_or_load_vocab()
            model = WordTransformer(len(vocab), pad_idx=stoi[PAD_TOKEN]).to(DEVICE)
            is_trained = False
            auto_cleaned = True

    return model, vocab, stoi, itos, raw_corpus, is_trained, auto_cleaned

# ==============================================================================
# 4. 30-SECOND TURBO TRAINING LOOP (TARGETS 1.1 - 2.0 LOSS)
# ==============================================================================
def train_model(model, stoi, raw_corpus, max_seconds=30.0, target_loss=1.1):
    if raw_corpus is None:
        raw_corpus = fetch_wikipedia_corpus()

    encoded_corpus = torch.tensor(encode(raw_corpus, stoi), dtype=torch.long)
    vocab_size = len(stoi)

    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        total_steps=250,
        pct_start=0.15
    )
    criterion = nn.CrossEntropyLoss(ignore_index=stoi[PAD_TOKEN])

    model.train()
    start_time = time.time()
    batches = 0
    batch_size = 24
    last_loss = 0.0

    progress_bar = st.progress(0)
    status_text = st.empty()

    while (time.time() - start_time) < max_seconds:
        max_start = len(encoded_corpus) - SEQ_LENGTH - 1
        if max_start <= 0:
            break

        offsets = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([encoded_corpus[i : i + SEQ_LENGTH] for i in offsets]).to(DEVICE)
        y = torch.stack([encoded_corpus[i + 1 : i + SEQ_LENGTH + 1] for i in offsets]).to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x).view(-1, vocab_size), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if batches < 249:
            scheduler.step()

        batches += 1
        last_loss = loss.item()
        elapsed = time.time() - start_time

        progress_bar.progress(min(elapsed / max_seconds, 1.0))
        status_text.text(f"⚡ Batch {batches} | Time: {elapsed:.1f}s / {max_seconds:.0f}s | Loss: {last_loss:.4f}")

        if last_loss <= target_loss:
            status_text.success(f"✅ Hit target loss {last_loss:.4f} in {elapsed:.1f}s ({batches} batches)!")
            break
    else:
        status_text.info(f"⏱️ Finished {max_seconds:.0f}s sprint | Final Loss: {last_loss:.4f} ({batches} batches)")

    torch.save(model.state_dict(), WEIGHTS_FILE)
    model.eval()
    return True

# ==============================================================================
# 5. GENERATION ENGINE
# ==============================================================================
def generate_response(model, stoi, itos, prompt, max_words=60, temperature=0.7, top_k=10):
    model.eval()
    context = encode(prompt, stoi)
    if not context:
        context = [stoi[UNK_TOKEN]]

    generated_words = [prompt.strip()]

    with torch.no_grad():
        for _ in range(max_words):
            x = torch.tensor(context[-SEQ_LENGTH:], dtype=torch.long).unsqueeze(0).to(DEVICE)
            logits = model(x)[:, -1, :] / temperature

            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            context.append(next_token)
            word = itos.get(next_token, "")

            if word in [".", "!", "?"]:
                generated_words.append(word)
                break
            elif word in [",", ";", ":"]:
                generated_words.append(word)
            else:
                generated_words.append(" " + word)

    return "".join(generated_words).strip()

# ==============================================================================
# 6. STREAMLIT USER INTERFACE
# ==============================================================================
st.title("⚡ Tenna-1.0 Turbo Transformer")
st.caption(f"Running locally on **{DEVICE.upper()}** | 30-Second Fast Convergence Build")

model, vocab, stoi, itos, raw_corpus, is_trained, auto_cleaned = load_model_system()

if auto_cleaned:
    st.info("🔄 Outdated `.pth` and `.json` files were automatically cleared and rebuilt for this version.")

with st.sidebar:
    st.header("⚙️ Model Controls")
    st.write(f"**Vocabulary Size:** {len(vocab):,} words")
    st.write(f"**Weights Saved:** {'✅ Yes' if os.path.exists(WEIGHTS_FILE) else '❌ Not yet'}")

    st.divider()
    temperature = st.slider("Temperature (Creativity)", min_value=0.1, max_value=1.5, value=0.7, step=0.1)
    max_words = st.slider("Max Generated Words", min_value=10, max_value=150, value=60, step=10)
    top_k = st.slider("Top-K Sampling", min_value=1, max_value=50, value=10, step=1)

    st.divider()
    st.subheader("⚡ 30s Turbo Training")
    train_seconds = st.number_input("Max Training Seconds", min_value=5, max_value=120, value=30, step=5)
    target_loss = st.number_input("Target Stop Loss", min_value=0.5, max_value=3.0, value=1.1, step=0.1)

    if st.button("🚀 Run 30s Training", use_container_width=True):
        with st.spinner("Training Tenna-1.0 Turbo..."):
            train_model(model, stoi, raw_corpus, max_seconds=float(train_seconds), target_loss=float(target_loss))
        st.rerun()

    if st.button("🗑️ Reset Model & Fetch New Wiki Data", use_container_width=True):
        clear_model_files()
        st.cache_resource.clear()
        st.rerun()

if not os.path.exists(WEIGHTS_FILE):
    st.warning("⚠️ Tenna-1.0 hasn't been trained yet! Click **🚀 Run 30s Training** in the left sidebar first.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_prompt := st.chat_input("Type a starting phrase for Tenna-1.0..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        reply = generate_response(
            model, stoi, itos, user_prompt,
            max_words=max_words,
            temperature=temperature,
            top_k=top_k
        )
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})