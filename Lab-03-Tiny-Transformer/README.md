# Lab 03 – Developing a Tiny Transformer Language Model

## Laboratory Session
**Lab 3:** Developing a Tiny Transformer Language Model
**Tools:** Python, PyTorch (CUDA), Hugging Face Datasets, NumPy, Matplotlib
**Hardware:** NVIDIA RTX 4050 Laptop GPU (6 GB)

## Objective
Build a GPT-style, decoder-only Transformer **from scratch** in PyTorch and train it for next-token prediction on the TinyStories dataset. The goal is to understand each component of the architecture, how a language model is trained and evaluated, and how model settings affect the quality of the generated text.

## Tasks and Implementation
All work is in [`notebooks/tiny_transformer.ipynb`](notebooks/tiny_transformer.ipynb).

| # | Task | Implementation |
|---|---|---|
| 1 | Load and explore the dataset | `roneneldan/TinyStories`, **streamed** to avoid a ~2 GB download: 20,000 training stories and the validation split. Story lengths, openings and character set analysed |
| 2 | Preprocess the text | **Character-level tokenizer** (97 characters + an `<EOS>` end-of-story token = 98 tokens); 17.9 M training tokens, 1.6 M validation tokens |
| 3 | Prepare training data | 256-character input chunks, with targets shifted by one position; PyTorch `Dataset`/`DataLoader` (batch size 64, 1,093 batches per epoch) |
| 4 | Build the Transformer | Token + positional embeddings, masked multi-head self-attention, feed-forward network (4×, GELU), residual connections, pre-LayerNorm, weight tying |
| 5 | Initialise the model | 10.78 M parameters; cross-entropy loss; AdamW (weight decay 0.1); warm-up + cosine learning-rate schedule |
| 6 | Train the model | 5 epochs with bfloat16 mixed precision and gradient clipping; best checkpoint kept by validation loss |
| 7 | Monitor training | Training/validation loss per epoch, per-step loss and the learning-rate curve |
| 8 | Evaluate the model | Validation loss, perplexity and bits per character vs uniform and unigram baselines; loss by position in the context window |
| 9 | Generate stories | Autoregressive sampling with temperature and top-k; several prompts; a temperature comparison |
| 10 | Experiment with settings | Layers (2/4/6), heads (1/3/6) and epochs (1–5) |
| 11 | Save the model | Weights, config, vocabulary and history saved to `models/tiny_transformer.pt`, then reloaded into a new model and verified |

**Model architecture**
```
Token embedding + Positional embedding
        │
  ┌─ Transformer Block × 6 ────────────────────────┐
  │  x = x + MaskedMultiHeadAttention(LayerNorm(x)) │
  │  x = x + FeedForward(LayerNorm(x))              │
  └─────────────────────────────────────────────────┘
        │
Final LayerNorm → Linear → logits (98 characters)
```
6 layers · 6 heads · 384-dimensional embeddings · 256-character context

**Sanity checks before training** (all passed)
1. Output shape `(64, 256, 98)`
2. Initial loss **4.70** ≈ ln(98) = **4.59**, i.e. the untrained model guesses uniformly, as expected
3. Changing a future token does **not** change earlier predictions, so the causal mask works

## Results and Evidence

### Training
| Epoch | Train loss | Val loss | Perplexity |
|---|---|---|---|
| 1 | 1.381 | 0.848 | 2.34 |
| 2 | 0.807 | 0.730 | 2.07 |
| 3 | 0.721 | 0.680 | 1.97 |
| 4 | 0.669 | 0.651 | 1.92 |
| 5 | 0.637 | **0.637** | **1.89** |

![Loss curves](results/fig_03_task-7-monitor-training.png)

### Evaluation vs baselines
| Model | Val loss | Perplexity | Bits per char |
|---|---|---|---|
| Uniform guessing | 4.585 | 98.0 | 6.62 |
| Unigram (character frequency) | 3.056 | 21.2 | 4.41 |
| **Tiny Transformer** | **0.637** | **1.89** | **0.92** |

**Loss by position in the context window.** Loss falls from **2.34** with one character of context to **0.59** with full context, which shows that attention is what gives the model its predictive power.

![Loss by position](results/fig_04_task-8-evaluate-the-model.png)

### Generated story (prompt: "Once upon a time")
> Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine and explore. One day, she saw a wise owl near the house. She wanted to cry and asked her mom what was wrong.
>
> "Mom, can I have the wise owl of the wise owl, please?" her mom asked.

**Effect of temperature** (prompt: "Once upon a time, there was a girl named Sue.")
| Setting | Behaviour |
|---|---|
| Greedy (0) | Grammatical but repetitive: *"She wanted to play with the box"* repeated |
| 0.5 | Safe, simple, coherent |
| 1.0 | More varied and creative |
| 1.5 | Breaks down: *"tryed"*, *"playingle"*, *"chizzing"* |

### Experiments (2 epochs each)
| Configuration | Params | Val loss | Time |
|---|---|---|---|
| 2 layers, 6 heads | 3.7 M | 0.827 | 135 s |
| 4 layers, 6 heads | 7.2 M | 0.742 | 260 s |
| 6 layers, 1 head | 10.8 M | 0.749 | 443 s |
| 6 layers, 3 heads | 10.8 M | 0.728 | 414 s |
| **6 layers, 6 heads** | **10.8 M** | **0.718** | 343 s |

![Experiment comparison](results/fig_05_results.png)
![Validation loss vs epochs](results/fig_06_results.png)

### Other figures
| Story length distribution | Causal attention mask |
|---|---|
| ![Story lengths](results/fig_01_text-length.png) | ![Causal mask](results/fig_02_sanity-checks.png) |

### Saved model
Reloading `models/tiny_transformer.pt` into a brand-new model gave an identical validation loss (**0.6373** vs **0.6373**).

## Observations
- **The model learned English from characters alone.** It produces mostly correct spelling, grammar, punctuation, dialogue and the typical TinyStories structure (named character, problem, resolution).
- **No overfitting.** Final training and validation loss are equal (0.637), helped by dropout and weight decay.
- **Weaknesses:** repetition (*"the wise owl of the wise owl"*), logic errors, and plot drift in long stories. The 256-character context window means the model cannot remember the start of a story.
- **Depth matters most.** Going from 2 to 4 layers lowered the loss by 0.085, and from 4 to 6 by only 0.024: diminishing returns. The 2-layer model's text has broken phrases (*"she was the forest"*).
- **Heads change *how* the model attends, not its size.** All head settings have 10.78 M parameters, yet 6 heads (0.718) beat 1 head (0.749).
- **The learning-rate schedule matters.** The 2-epoch run (learning rate fully decayed) reached 0.718 at epoch 2, better than the 5-epoch run's 0.730 at its epoch 2.

**Challenges encountered**
- **GPU memory overflow.** The first version computed attention manually, storing the full 256×256 attention matrix for every head and layer. This filled the 6 GB of VRAM, Windows spilled into system RAM, and an epoch took **~1,470 s**. Switching to PyTorch's fused `scaled_dot_product_attention` (same maths, no stored matrix) cut this to **~190 s**, about **7× faster**. The manual version is kept in the code for reference.
- **Notebook execution order.** Running cells out of order caused `NameError`s, and re-running the model-creation cell replaced the trained model with an untrained one. Lesson: run cells in order, and save trained weights to disk straight after training.
- **Dataset size.** Streaming from Hugging Face avoided downloading the full ~2 GB training set.
- **Encoding errors in the data.** A few stories contain broken characters (`â`, `€`, `™`). They became part of the vocabulary, and one appeared in high-temperature output.

## Learning Outcomes
- Implemented every part of a decoder-only Transformer by hand and verified it with targeted tests (initial loss, causal mask).
- Understood how self-attention, the causal mask, multi-head attention, residual connections and LayerNorm each contribute to a working language model.
- Learned the full training workflow: tokenisation, next-token targets, cross-entropy loss, backpropagation, AdamW, learning-rate scheduling, gradient clipping, mixed precision and checkpointing.
- Learned to evaluate language models with perplexity and meaningful baselines, not just raw loss.
- Saw how sampling settings (temperature, top-k) trade off coherence and creativity.
- Gained practical GPU experience: diagnosing memory overflow, and the performance impact of fused attention kernels.
- Understood why real LLMs use sub-word tokenizers, longer contexts and far more data and parameters.

## How to Run
```bash
cd Lab-03-Tiny-Transformer
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA build; see pytorch.org
pip install -r requirements.txt
```
Open `notebooks/tiny_transformer.ipynb` and run the cells in order. Training takes ~16 minutes on an RTX 4050. To skip training, load `models/tiny_transformer.pt`.

## Folder Contents
```
Lab-03-Tiny-Transformer/
├── README.md
├── requirements.txt
├── notebooks/
│   └── tiny_transformer.ipynb
├── models/
│   └── tiny_transformer.pt   # weights + config + vocabulary + history
└── results/                  # figures exported from the notebook
```

## Reference
Eldan, R. and Li, Y. (2023) *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759.