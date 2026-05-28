<div align="center">

<h1>🤖 AJEEB AI</h1>
<h3>India's Open-Source Hindi/Hinglish Language Model</h3>

<p>
  <img src="https://img.shields.io/badge/version-3.0-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/language-Hindi%20%7C%20Hinglish-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/params-~30M-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/GPU-T4%20Ready-red?style=for-the-badge" />
</p>

<p><em>"Apni bhasha ka apna AI"</em></p>

</div>

---

## 🌟 What is AJEEB?

**AJEEB AI** is a custom-built Hindi/Hinglish language model with a novel attention mechanism called **Hybrid Binary Attention (HBA)** — designed from scratch for low-resource Indian language understanding.

Unlike standard transformers that use only float attention, AJEEB introduces a dual-path formula:

```
S = α · S_binary + β · S_float
```

Where:
- `S_binary = 2·popcount(Q_h XNOR K_h) − d_h` — fast binary similarity
- `S_float  = Q_f · K_f^T` — standard float attention
- `α` and `β` are **learnable per-head parameters**

This makes each attention head adaptively balance precision and speed.

---

## 🤝 Open for Collaboration!

> **Akele nahi banana chahta — milke banate hain!**

This project is open for contributors. If AJEEB AI generates commercial revenue (API, SaaS, enterprise), **revenue will be shared with active contributors** based on their contribution.

Interested? Open an Issue or DM on Twitter: [@giridhari_code](https://twitter.com)

---

## 🧠 Model Family

| Model | Kaam | Language | Status |
|-------|------|----------|--------|
| **AJEEB Das** | General Hindi/Hinglish chat | Hindi + Hinglish | ✅ Active |
| **AJEEB Agri** | Kisan AI — Agriculture specialist | Hindi + Hinglish | ✅ Active |
| **AJEEB Pro** | Advanced reasoning | Multilingual | 🔜 Coming Soon |

---

## 🏗️ Architecture

```
AJEEB V3 Transformer
├── Embedding Layer       (vocab_size=8000, d_model=256)
├── 6× Transformer Blocks
│   ├── HBA Multi-Head Attention  ← Novel formula
│   │   ├── Binary Path (W_Qb, W_Kb) — XNOR + popcount
│   │   ├── Float Path  (W_Qf, W_Kf) — standard dot product
│   │   └── Learnable α, β per head
│   ├── LayerNorm
│   └── FFN (d_model × 4 = 1024)
└── Output Projection     (d_model → vocab_size)

Total: ~30M parameters — runs on free Colab T4!
```

**Key differences from standard Transformer:**

| Feature | Standard | AJEEB HBA |
|--------|----------|-----------|
| Attention | Float only | Binary + Float |
| α, β weights | — | Learnable per head |
| Q, K projections | 2 matrices | 4 matrices (Qb, Kb, Qf, Kf) |
| Training | Standard backprop | STE for binary path |

---

## 📁 Project Structure

```
AJEEB_V3/
├── config.py                 ← Single source of truth (sab yahan se)
├── tokenizer.py              ← BPE tokenizer (Hindi/Hinglish)
├── engine.py                 ← Main inference engine
├── cli.py                    ← Interactive chat interface
├── merge_checkpoints.py      ← Merge pretrain + SFT checkpoints
│
├── model/
│   ├── attention.py          ← HBA Attention (core formula) ⭐
│   └── transformer.py        ← Full model
│
├── family/
│   └── models.py             ← Das + Agri + Coming Soon
│
├── training/
│   ├── trainer.py            ← Training engine
│   └── train_colab.py        ← Google Colab training script
│
├── utils/
│   └── checkpoint.py         ← Save / load / merge utilities
│
└── checkpoints/              ← Put .pt files here
    ├── vocab.json
    ├── pretrain_best.pt
    ├── sft_agri_best.pt
    └── ajeeb_best.pt         ← Merged (CLI uses this)
```

---

## 🚀 Quick Start (Inference)

### 1. Install dependencies

```bash
git clone https://github.com/giridhari-code/Ajeeb_AI.git
cd Ajeeb_AI
pip install -r requirements.txt
```

### 2. Add checkpoints

```
checkpoints/
├── vocab.json
└── ajeeb_best.pt     ← merged checkpoint
```

> Don't have checkpoints? Train your own — see Training section below.

### 3. Start chatting!

```bash
# Default (Agri model — kisan AI)
python cli.py

# Chat model
python cli.py --model das

# Agri model (explicit)
python cli.py --model agri
```

### CLI Commands

| Command | Kaam |
|---------|------|
| `/model agri` | Switch to Agri model |
| `/model das` | Switch to Chat model |
| `/models` | List all models |
| `/status` | Engine info |
| `/temp 0.8` | Set temperature |
| `/topk 40` | Set Top-K sampling |
| `/exit` | Exit |

---

## 🎓 Training (Google Colab T4)

### Training Pipeline

```
1. Tokenizer Build  →  BPE vocab from Hindi/Hinglish data
2. Pretrain         →  Language modeling (next token prediction)
3. Agri SFT         →  Fine-tune on Kisan Q&A data
4. Chat SFT         →  Fine-tune on general Hindi conversation
5. Merge            →  ajeeb_best.pt (combined checkpoint)
```

### Run on Colab

```python
# 1. Upload your data in train_colab.py
# 2. Run:
!python training/train_colab.py
```

### Training Config (from `config.py`)

```python
d_model     = 256      # hidden dimension
num_heads   = 8        # attention heads
num_layers  = 6        # transformer layers
vocab_size  = 8000     # BPE vocabulary
max_seq_len = 512      # max tokens

learning_rate  = 3e-4
batch_size     = 16
grad_accum     = 2     # effective batch = 32
pretrain_epochs = 5
sft_epochs     = 3
```

---

## 📦 Requirements

```
torch>=2.0.0
numpy>=1.24.0
tqdm>=4.65.0
```

---

## 🗺️ Roadmap

- [x] HBA Attention — novel formula
- [x] BPE Tokenizer for Hindi/Hinglish
- [x] AJEEB Das — General chat model
- [x] AJEEB Agri — Kisan AI model
- [x] Colab T4 training support
- [ ] AJEEB Pro — Advanced reasoning (Coming Soon)
- [ ] Hugging Face model upload
- [ ] REST API / FastAPI wrapper
- [ ] Web demo (Gradio / Streamlit)
- [ ] Larger vocab (16K+)
- [ ] Multi-GPU training support

---

## 🤲 Contributing

Contributions welcome! Koi bhi contribute kar sakta hai:

- 🐛 Bug fixes
- 📊 Training data (Hindi/Hinglish conversations, Kisan Q&A)
- 🧠 Model improvements
- 📖 Documentation
- 🌐 Language expansion

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a PR.

> **Revenue Sharing:** If this project generates commercial income, contributors will receive a share proportional to their contributions. See [COLLABORATION.md](COLLABORATION.md) for details.

---

## 👨‍💻 Author

**Giridhari Karmakar** — AI Research 2026

- Twitter/X: [@giridhari_code](https://twitter.com)
- GitHub: [giridhari-code](https://github.com/giridhari-code)

---

## 📄 License

MIT License — free to use, modify, and distribute. See [LICENSE](LICENSE) for details.

---

<div align="center">

**⭐ Agar project acha laga toh star karo — bahut motivation milta hai!**

*Built with ❤️ for India, in India's languages*

</div>
