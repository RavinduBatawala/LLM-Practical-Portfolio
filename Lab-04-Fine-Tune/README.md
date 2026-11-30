# Lab 04 – Fine-Tuning an LLM using LoRA

## Laboratory Session
**Lab 4:** Fine-Tuning an LLM using LoRA/QLoRA
**Tools:** Python, PyTorch (CUDA), Hugging Face Transformers, Datasets, PEFT, TRL, Accelerate, bitsandbytes
**Hardware:** NVIDIA RTX 4050 Laptop GPU (6 GB, bfloat16 support)
**Model:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

## Objective
Fine-tune a small instruction-tuned language model so that it answers customer questions about a specific business: *NovaByte Computers*, a fictional computer shop in Colombo. The lab uses **LoRA** (parameter-efficient fine-tuning) with Hugging Face **PEFT** and **TRL's `SFTTrainer`**, then compares the original and fine-tuned models on the same questions, including questions that were not in the training data.

## Tasks and Implementation
All work is in [`notebooks/lora_finetune.ipynb`](notebooks/lora_finetune.ipynb).

| # | Task | Implementation |
|---|---|---|
| 1 | Install libraries | `transformers 5.24`, `datasets 5.2`, `peft 0.22`, `trl 1.19`, `accelerate 1.16`, `bitsandbytes 0.50`; PyTorch 2.15 with CUDA 13.2 |
| 2 | Check the GPU | RTX 4050 Laptop GPU, 6.4 GB VRAM, bfloat16 supported (answers to the lab questions are recorded in the notebook) |
| 3 | Choose a model | **Qwen2.5-0.5B-Instruct** (494 M parameters, Apache 2.0, ~1 GB in bfloat16), compared with SmolLM2-360M-Instruct |
| 4 | Create a dataset | **40 Q&A pairs** about the shop ([`data/computer_shop_qa.jsonl`](data/computer_shop_qa.jsonl)), plus a **10-question test set** not in the training data ([`data/test_questions.json`](data/test_questions.json)) |
| 5 | Configure LoRA | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all linear layers. **8.8 M trainable parameters out of 503 M (1.75%)** |
| 6 | Supervised fine-tuning | TRL `SFTTrainer`, prompt-completion chat format (loss on answer tokens only), cosine schedule, bfloat16 |
| 7 | Compare models | Original vs fine-tuned on the **same 13 questions**: 3 from training, 8 reworded (unseen), 2 general knowledge |
| 8 | Test unseen questions | 5 questions whose answers are **not** in the shop data, to test for hallucination |

**Why a fictional shop?** The original model cannot already know these facts. When asked about the opening hours it replied *"I don't have access to real-time information"*, so any correct answer after training must come from fine-tuning.

**Why LoRA and not QLoRA?** The 0.5B model needs only ~1 GB in bfloat16, so GPU memory was not a constraint. QLoRA (4-bit) mainly helps larger models (e.g. 7B), and here it would only add quantisation error and slow training down.

### Two training runs

| | Run 1 | Run 2 |
|---|---|---|
| Training data | 40 pairs | **168 pairs**: each question plus **3 reworded versions**, and **8 "I don't know" examples** ([`data/computer_shop_qa_augmented.jsonl`](data/computer_shop_qa_augmented.jsonl)) |
| Epochs / batch size | 10 / 4 | 5 / 8 |
| Steps | 100 | 105 |
| Training time | 28 s | 38 s |

Run 2 was designed after analysing Run 1's overfitting (see Observations).

## Results and Evidence

### Training curves
Both runs reach ~100% token accuracy on their training answers.
![Run 1 vs Run 2 training](results/fig_03_run-2-reducing-overfitting.png)

### Original vs fine-tuned (13 questions)

| Question type | Original | Run 1 | Run 2 |
|---|---|---|---|
| Seen in training (3) | 0 | 3 | 2 |
| Reworded, unseen (8) | 0 | 1 | **7** |
| General knowledge (2) | 2 | 2 | 2 |
| **Total (manual review)** | **2 / 13** | **6 / 13** | **11 / 13** |

![Keyword-check comparison](results/fig_04_run-2-reducing-overfitting.png)

*The chart shows the automatic keyword check (Run 1 = 7, Run 2 = 10). The table above is the **manual** review: the keyword check gave Run 1 a false positive, and marked Run 2's correct iPhone answer ("does not sell Apple products") as wrong.*

**Example: "How much will it cost to send a laptop to Kandy?"** (not in the training data)

| Model | Answer |
|---|---|
| Original | "I'm sorry, but I can't assist with that." |
| Run 1 | "Sending an entire laptop from Colombo costs **LKR 2,500**…" ❌ invented |
| Run 2 | "Island-wide delivery costs a flat **LKR 1,500** and takes 2 to 4 working days." ✅ |

**Example: "Can I pay for a laptop monthly?"**

| Model | Answer |
|---|---|
| Original | Generic advice about AWS, Azure and freelancing platforms |
| Run 1 | "a one-time LKR 16,000 installation charge and a monthly subscription of LKR 7,500…" ❌ invented |
| Run 2 | "We offer 0% installment plans for up to 12 months with selected bank credit cards…" ✅ |

### Questions outside the training data

| Question | Original | Fine-tuned (Run 2) |
|---|---|---|
| Branch in Kandy? | ❌ Calls Kandy "the capital city of Sri Lanka" | ❌ "Yes", then gives the Colombo address |
| Who is the manager? | ✅ Says it does not know | ✅ "I don't have that information. Please contact…" |
| RTX 4090 price? | ⚠️ A 2023 US price | ❌ "RTX graphics cards from 128GB to 512GB, from LKR 360,000" |
| Laptop rental? | ⚠️ Vague | ❌ Answers about refurbished laptops |
| Repair my printer? | ⚠️ Generic tips | ❌ "We repair laptops and desktops" |

Full answers: [`results/original_vs_finetuned.csv`](results/original_vs_finetuned.csv) and [`results/unknown_questions.csv`](results/unknown_questions.csv).

### Saved adapter
The LoRA adapter was saved to `models/lora-adapter/` (46.7 MB including tokenizer files). Reloading it onto a fresh copy of the base model produced **identical answers**.

## Observations
- **LoRA is very efficient.** Training 1.75% of the parameters took under a minute and produced a small adapter instead of a full ~1 GB model copy. The base weights stay unchanged: disabling the adapter restores the original model's behaviour.
- **Run 1 overfitted.** With 100% token accuracy on only 40 examples, the model memorised the exact training sentences. For reworded questions it copied the shop's confident tone but **invented facts** (*"we close at 10:00 AM"*, *"LKR 2,500"*, *"Yes, we sell iPhones"*). Only 1 of 8 reworded questions was correct.
- **Data augmentation fixed most of this.** Training on 3 reworded versions of every question (Run 2) raised reworded-question accuracy from **1/8 to 7/8**, and the model stopped inventing numbers for known topics.
- **The type of error changed.** Run 2 answers almost always with a real training answer, word for word. Its mistakes come from choosing the **wrong** real answer for similar questions: the laptop warranty was answered with the desktop (3-year) or accessories (6-month) warranty.
- **Fine-tuning does not teach the model what it doesn't know.** For questions outside the data, Run 2 admitted it didn't know only **1 time in 5**. Otherwise it forced the nearest memorised answer, sometimes combining facts into a new false answer. 8 "I don't know" examples were not enough against 160 factual examples.
- **General knowledge drifted slightly.** Both runs still answered "Tokyo" and "Random Access Memory", but added inaccurate details (e.g. "RAM can store up to 32 GB").

**Challenges encountered**
- **Misleading automatic scores.** The first keyword check gave the *original* model 6/13, but reading the answers showed 4 false positives (e.g. *"Apple provides a 2-year warranty"* matched the NovaByte laptop warranty). The keywords were tightened, and every result was also reviewed manually.
- **Notebook state.** Training with PEFT adds the LoRA layers into the original model object, so Run 2 needed a freshly loaded base model. Re-running an earlier cell after the original model had been deleted caused an error; the notebook was re-run top to bottom to make sure it runs cleanly in order.
- **Library versions.** Recent versions renamed some arguments (`torch_dtype` → `dtype`, `max_seq_length` → `max_length`), so the code follows the current Transformers 5 / TRL 1.x APIs.

## Learning Outcomes
- Understood how LoRA works (frozen weights plus a low-rank update `W + BA`) and why it makes fine-tuning possible on a laptop GPU.
- Learned when QLoRA is worth using (memory-limited GPUs, large models) and when it is not.
- Prepared a supervised fine-tuning dataset in conversational prompt-completion format, and used TRL's `SFTTrainer` with PEFT.
- Learned to **diagnose overfitting** from model outputs, and to fix it with **data augmentation** and fewer epochs.
- Designed a fair evaluation: a held-out test set, a leakage check, and both automatic and manual scoring. Learned that keyword metrics alone can be misleading.
- Saw first-hand that fine-tuning is effective for **style and format** but unreliable for **storing facts**, and that it can increase confident hallucination. This motivates **RAG** (Lab 5).

## How to Run
From the repository root:
```bash
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build; see pytorch.org
pip install -r Lab-04-Fine-Tune/requirements.txt
```
Open `Lab-04-Fine-Tune/notebooks/lora_finetune.ipynb` and run all cells (about 5 minutes on an RTX 4050; the model downloads automatically from Hugging Face).

## Folder Contents
```
Lab-04-Fine-Tune/
├── README.md
├── requirements.txt
├── data/
│   ├── computer_shop_qa.jsonl            # 40 training pairs (Run 1)
│   ├── computer_shop_qa_augmented.jsonl  # 168 training pairs (Run 2)
│   └── test_questions.json               # 10 unseen test questions
├── notebooks/
│   └── lora_finetune.ipynb
├── models/
│   └── lora-adapter/                     # saved LoRA adapter (Run 2)
└── results/                              # figures and answer comparisons (CSV)
```

## References
- Hu, E.J. et al. (2021) *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
- Dettmers, T. et al. (2023) *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314.
- Qwen Team (2024) *Qwen2.5 Technical Report.* arXiv:2412.15115.
- Hugging Face (2026) *PEFT* and *TRL* documentation. Available at: https://huggingface.co/docs
