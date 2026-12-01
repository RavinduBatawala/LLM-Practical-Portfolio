# LLM Practical Portfolio – PUSL3205

**Module:** PUSL3205 – Large Language Models and Generative AI
**Student:** Ravindu Batawala (BSc (Hons) Data Science, University of Plymouth – NSBM Green University)
**Assessment:** P1 – Practical Portfolio

This repository documents the six laboratory sessions of the module. The labs go from classical machine learning, through building and fine-tuning language models, to retrieval-augmented generation and tool-using AI agents. Each lab folder has its own README with the six required sections: **Laboratory Session, Objective, Tasks and Implementation, Results and Evidence, Observations, Learning Outcomes**.

## Laboratory Sessions

| Lab | Title | What was built | Key result |
|-----|-------|----------------|------------|
| [01](Lab-01-Machine-Learning/) | Sentiment Analysis with Traditional ML | Text preprocessing, Bag-of-Words / TF-IDF, 6 classifiers on 3,000 review sentences | Best: TF-IDF + Linear SVM, **84.5% accuracy** (F1 0.849) |
| [02](Lab-02-LLM-Everyday-Life/) | LLMs in Everyday Life | **Rupee Buddy**: a chat-first budgeting assistant for students (5-screen mock-up + working LLM prototype) | Expense parser improved over 3 versions; final version parses all test messages with **no invented amounts** |
| [03](Lab-03-Tiny-Transformer/) | Tiny Transformer Language Model | GPT-style decoder-only Transformer built **from scratch** in PyTorch, trained on TinyStories | 10.78 M parameters, validation perplexity **1.89** (character level) |
| [04](Lab-04-Fine-Tune/) | Fine-Tuning an LLM with LoRA | Qwen2.5-0.5B-Instruct fine-tuned (PEFT + TRL) as a computer-shop assistant | Correct answers **2/13 → 11/13**; overfitting in Run 1 fixed by data augmentation in Run 2 |
| [05](Lab-05-RAG-Pipeline/) | RAG Pipeline | University knowledge assistant: ChromaDB, local embeddings, cross-encoder reranking, cited answers, Streamlit app | Reranking raised correct answers **6/11 → 9/11**; document headers raised retrieval to **11/11** |
| [06](Lab-06-AI-Agents/) | Tool-Using AI Agents | Agents with desktop tools, SQLite memory, RAG and Google Calendar (with human approval), plus a no-code n8n agent | All 5 parts working on a **local** Llama 3.2 3B model |

**[Final Reflection](Final-Reflection.md):** what I learned across the module as a whole.

## Repository Structure

```
LLM-Practical-Portfolio/
├── README.md
├── Final-Reflection.md
├── Lab-01-Machine-Learning/     notebooks/, data/, screenshots/
├── Lab-02-LLM-Everyday-Life/    group-activity/, prototype/, screenshots/
├── Lab-03-Tiny-Transformer/     notebooks/, models/, results/
├── Lab-04-Fine-Tune/            notebooks/, data/, models/, results/
├── Lab-05-RAG-Pipeline/         ingest.py, rag_pipeline.py, app.py, evaluate.py, results/, screenshots/
├── Lab-06-AI-Agents/            part_a … part_d agents, n8n/, screenshots/
└── scripts/                     export_figures.py (saves notebook figures as PNG evidence)
```

## Environment

| | |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) |
| Language | Python 3.12 |
| Local models | Ollama: Llama 3.2 3B, Qwen3 Embedding 0.6B |
| Main libraries | scikit-learn, NLTK, PyTorch, Hugging Face Transformers / PEFT / TRL, LangChain, ChromaDB, Streamlit |
| Other tools | Docker, n8n, Google Calendar API |

Each lab has its own `requirements.txt`. To run a lab:

```bash
cd Lab-0X-...
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Labs 2, 5 and 6 also need [Ollama](https://ollama.com) running locally:

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

## Files Not Included in This Repository

Some files are excluded through `.gitignore` on purpose:

| Excluded | Reason |
|----------|--------|
| `credentials.json`, `token.json` (Lab 6) | Google OAuth secrets |
| `memory.db` (Lab 6) | Personal agent memory |
| `Lab-05-RAG-Pipeline/docs/*.pdf` | University documents, not for public sharing |
| `chroma_db/`, `data/` (Lab 5) | Vector database, rebuilt locally by `ingest_folder.py` |
| `Lab-04-Fine-Tune/outputs/` | Training checkpoints (the final adapter is saved in `models/`) |
| `venv/`, `rag_env/` | Virtual environments |

## Key Themes Across the Labs

- **From counting words to understanding context:** Lab 1's Bag-of-Words models cannot read word order or meaning; Labs 3–6 show how Transformers and LLMs handle this.
- **Choosing the right way to adapt a model:** prompting (Lab 2), fine-tuning (Lab 4) and retrieval (Lab 5) were each used where they fit best.
- **Evaluate, don't assume:** every lab compares configurations with measured results, and several found failure modes (overfitting, hallucinated values, wrong dates) that only showed up through testing.
- **Local and private by default:** all LLM work runs on local models through Ollama, so no personal or university data is sent to external APIs.