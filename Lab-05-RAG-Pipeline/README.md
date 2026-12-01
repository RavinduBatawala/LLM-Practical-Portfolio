# Lab 05 – Building a RAG Pipeline (University Knowledge Assistant)

## Laboratory Session
**Lab 5:** Building a Retrieval-Augmented Generation (RAG) Pipeline
**Tools:** Python 3.12, LangChain, ChromaDB, Ollama, Streamlit, PyMuPDF, Sentence-Transformers
**Models (local, via Ollama):** Llama 3.2 3B (LLM) · Qwen3 Embedding 0.6B (embeddings) · `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker)

## Objective
Build a document-grounded university assistant that answers questions **only from university PDFs**, cites its sources, and says when the answer is not available. The system is extended to read **multiple PDFs** and to accept **user uploads**, and three retrieval configurations are evaluated on a custom question set.

## Tasks and Implementation

| Task | Implementation |
|---|---|
| Environment | Python 3.12 virtual environment `rag_env`; dependencies saved with `pip freeze > requirements.txt` |
| Models | `ollama pull llama3.2:3b` and `ollama pull qwen3-embedding:0.6b`, all running locally |
| Ingestion (`ingest.py`) | PDF → PyMuPDF → 1,000-character chunks (150 overlap) → embeddings → ChromaDB. Each PDF is identified by its SHA-256 hash, so duplicates are skipped |
| Retrieval and generation (`rag_pipeline.py`) | Top-10 vector search → cross-encoder **reranking** → best 3 chunks → Llama 3.2 answers with `[Source N]` citations, using a system prompt that forbids invented information |
| Chat app (`app.py`) | Streamlit chat with a sidebar to **upload multiple PDFs**, a list of stored documents, and expandable retrieved sources |
| **Task: multiple PDFs** | `ingest_folder.py` indexes every PDF in `docs/` in one run; the app also accepts several uploads at once |
| Enhancement | **Contextual document headers**: each chunk starts with its document title (e.g. *"Document: PUSL3205 Lab Sheet 4"*), so questions that name a document can find it |
| Evaluation (`evaluate.py`) | 14 questions (11 answerable with reference answers, 3 unanswerable) run through 3 configurations |

**Knowledge base (8 PDFs, 57 pages):** NSBM Faculty of Computing Awards Handbook, PUSL3205 Lab Sheets 1–6 and the PUSL3205 Assessment Brief. *(The PDFs are university documents and are not included in this public repository; `docs/` is ignored by git.)*

**Architecture**
```
PDFs ─► PyMuPDF ─► chunks (+ document header) ─► Qwen3 Embedding ─► ChromaDB
                                                                      │
Question ─► Qwen3 Embedding ─► top-10 similar chunks ─────────────────┘
                                   │
                                   ▼
                     Cross-encoder reranker ─► top-3 chunks
                                   │
                                   ▼
          Llama 3.2 3B + rules (use only the context, cite sources,
          say "unavailable" if not found) ─► answer + [Source N]
```

The advanced-RAG enhancement and evaluation were completed **individually**.

## Results and Evidence

### Chat application
| Deadline and Lab 4 questions | Unanswerable question |
|---|---|
| ![Chat 1](screenshots/chat_deadline_and_lab4.png) | ![Chat 3](screenshots/chat_vice_chancellor.png) |

![Degree programmes](screenshots/chat_degrees.png)

### Evaluation: 3 configurations, 14 questions

| Configuration | Correct document in top-3 | Answer correct (11) | Abstained correctly (3) | Avg latency |
|---|---|---|---|---|
| A: Vector search only (top-3) | 10/11 | 6/11 | 3/3 | 2.1 s |
| **B: Vector + reranker** (provided code) | 10/11 | **9/11** | 3/3 | 2.9 s |
| C: Vector + reranker + document headers | **11/11** | 8/11 | 3/3* | 2.0 s |

\*The automatic script scored C as 2/3, but the "failed" answer was *"The retrieved context does not provide information on the tuition fee"*, which is a correct abstention. The phrase was missing from the script's list of abstention phrases.

![Evaluation chart](results/evaluation_chart.png)

Full answers: [`results/evaluation_results.csv`](results/evaluation_results.csv) · Questions and reference answers: [`eval_questions.json`](eval_questions.json)

## Observations
- **Reranking gave the biggest improvement (6 → 9 correct answers).** A and B retrieve the same documents, but the cross-encoder puts the most relevant chunk first, and the small 3B model answers far more reliably when the best evidence is at the top of the context.
- **RAG abstains reliably.** All configurations correctly said the answer was unavailable for every unanswerable question (Vice Chancellor, tuition fee, student numbers). In Lab 4, the fine-tuned model admitted it didn't know only 1 time in 5; here the system prompt and the retrieved evidence make the model's uncertainty visible.
- **Document headers fixed retrieval of the right document but not of the right chunk.** Lab Sheet 4's text never contains the words "Lab 4", so configurations A and B never found it. With headers, configuration C found it (11/11). However, it retrieved the chunk with tasks 5–8 instead of the chunk listing the models, so the answer was still "not stated". The same happened for the word-count question: right document, wrong chunk.
- **"Correct document retrieved" overstates retrieval quality.** A document-level metric counts a hit even when the chunk containing the answer is missing. A chunk-level metric (or Recall@k on the exact passage) would be more accurate.
- **Conflicting information is not detected.** The brief says coursework is worth **30%** in its table but also *"contributes 50%"* in the text. All three configurations answered "50%" without mentioning the conflict, even though the prompt instructs the model to explain conflicts. The 3B model does not follow this rule reliably.
- **Only 3 chunks reach the LLM**, which limits list-style questions: asked for the Faculty's degree programmes, the assistant listed only 1 of the 5 degrees in the handbook.
- **Latency is low** (about 2–3 s per question on an RTX 4050 Laptop GPU), and reranking adds less than a second.

**Challenges encountered**
- The first question after starting the app is slow (~30 s), because the reranker model downloads once from Hugging Face.
- Automatic scoring needed manual checking: keyword and phrase matching produced false negatives (an abstention worded differently), so every failure was reviewed by reading the answer.

## Learning Outcomes
- Built a complete local RAG pipeline: document loading, chunking, embeddings, vector database, retrieval, reranking and grounded generation with citations.
- Learned why **reranking** (a cross-encoder that reads the question and chunk together) is more accurate than embedding similarity alone.
- Learned that retrieval failures often come from **vocabulary mismatch** (the user says "Lab 4", the document never does) and **chunk boundaries** (the answer is split away from the retrieved chunk).
- Designed an evaluation with answerable and unanswerable questions, and learned the limits of automatic metrics.
- Saw how RAG compares with fine-tuning (Lab 4): RAG answers from evidence and can say "unavailable", whereas a fine-tuned model tends to answer confidently from memory.
- **Next improvements to try:** hybrid search (BM25 + vectors) for exact terms such as module codes, retrieving more chunks for list questions, section-based chunking, and a retrieval-quality check before answering.

## How to Run
```powershell
cd Lab-05-RAG-Pipeline
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b

# put PDFs in docs/, then:
python ingest_folder.py      # index all PDFs
streamlit run app.py         # chat app
python evaluate.py           # evaluation (A/B/C)
```

## Folder Contents
```
Lab-05-RAG-Pipeline/
├── README.md
├── requirements.txt
├── app.py                 # Streamlit chat app with multi-PDF upload
├── ingest.py              # PDF loading, chunking, embedding, ChromaDB storage
├── ingest_folder.py       # index every PDF in docs/
├── rag_pipeline.py        # retrieval, reranking, grounded generation
├── evaluate.py            # compares configurations A, B and C
├── eval_questions.json    # 14 questions with reference answers
├── results/               # evaluation CSV and chart
├── screenshots/           # chat app evidence
└── docs/                  # source PDFs (not committed)
```

## References
- Lewis, P. et al. (2020) *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
- Nogueira, R. and Cho, K. (2019) *Passage Re-ranking with BERT.* arXiv:1901.04085.
- LangChain, ChromaDB and Ollama documentation (2026).