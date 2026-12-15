# Domain-Specific LLM: Continual Pre-Training and QLoRA Fine-Tuning

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
![Transformers](https://img.shields.io/badge/transformers-5.23-yellow)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20L40S-76b900)

An end-to-end pipeline that turns raw PDFs into a domain-adapted, instruction-following language model.
Public **NIST cloud-security and cybersecurity publications** are cleaned into a corpus, used for **Continual Pre-Training (CPT)** of
`Qwen/Qwen2.5-0.5B`, and then used to build an instruction dataset for **QLoRA** supervised fine-tuning.
Everything runs from one notebook, [`Assignment_1A_CPT_SFT_L40S.ipynb`](Assignment_1A_CPT_SFT_L40S.ipynb).

This is Assignment 1A of the LLM / Generative AI coursework (15 marks: Part A, CPT, 10; Part B, QLoRA, 5).

## Contents
- [Pipeline](#pipeline)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [How each step works](#how-each-step-works)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Contribution](#contribution)
- [Data and licences](#data-and-licences)

## Pipeline

```mermaid
flowchart LR
    A[7 NIST PDFs] --> B[Page-by-page extraction<br/>PyMuPDF]
    B --> C[Cleaning<br/>length, quality, dedup, language]
    C --> D[52 documents<br/>domain_corpus/*.txt]
    D --> E[Tokenise + pack<br/>BOS/EOS, Parquet]
    E --> F[CPT<br/>full fine-tune, 2 epochs]
    F --> G[Perplexity +<br/>forgetting check]
    D --> H[Instruction dataset<br/>JSONL, 80/20 split]
    F --> I[QLoRA<br/>4-bit NF4, Adapter B]
    H --> I
    I --> J[Comparative evaluation<br/>Base / CPT / CPT+QLoRA]
```

| Part | Step | What it does |
|---|---|---|
| A | 1 | Extract text page by page, clean it, and report document counts after every filter |
| A | 2 | Reuse the model's own tokenizer, wrap each document in BOS/EOS, pack into fixed blocks, save Parquet |
| A | 3 | Load with `AutoModelForCausalLM`, audit the architecture, check `lm_head`, record a baseline |
| A | 4 | Train with a custom `TrainerCallback` that logs loss, plot the curve, save the checkpoint |
| A | 5 | Domain perplexity on a held-out split, plus a catastrophic-forgetting check |
| B | B1 | Build `instruction_dataset.jsonl` from the cleaned corpus with an 80/20 split |
| B | B2 | QLoRA (Adapter B: r=16, alpha=32, `q_proj`/`v_proj`) trained with `SFTTrainer` and a chat template |
| B | B3 | Compare Base, CPT, CPT with chat template, and CPT with the adapter on the same domain prompts |

## Results

One full run on a single **NVIDIA L40S (44.5 GB)**, Python 3.11, PyTorch 2.6.0+cu124. All numbers are produced by the notebook.

| Stage | Result |
|---|---|
| Corpus | 7 PDFs, 465 pages, 60 logical documents, **52** after cleaning, 130,507 words |
| Tokens | 189,604 tokens; 151 train / 12 validation / 20 held-out blocks of 1,024 |
| Model | `Qwen/Qwen2.5-0.5B`, 494 M parameters, `lm_head` 151,936 equals `config.vocab_size` |
| CPT training | 38 optimizer steps; loss 2.31 to 1.66 (mean of first and last 3 logs); validation loss per epoch 2.356, 2.330 |
| **Domain perplexity** | **10.18 to 8.49 (16.6 % reduction)** on held-out documents |
| Forgetting | General-text perplexity 7.79 to 8.19 (+5.0 %); 2 of 3 general facts retained (the base model also missed the third) |
| Instruction data | 596 pairs: 477 train / 119 eval, no answer shared between splits |
| QLoRA | 1,081,344 trainable parameters (0.22 %), 0.6 min, 20.4 GB peak memory |
| Response NLL (30 held-out pairs) | 2.514 to 2.213 with the adapter (12.0 % lower) |
| Token F1 against references | 0.132 to 0.211 |

Keyword coverage on the three domain prompts (share of expected NIST terms in the answer):

| Model | Coverage |
|---|---|
| Base | 37 % |
| CPT | 58 % |
| CPT + chat template | 52 % |
| CPT + QLoRA (Adapter B) | 32 % |

The adapter fits the held-out reference answers better (lower NLL, higher F1) but scores lower than raw CPT on this three-prompt keyword check.
Three prompts are too few to settle this, and keyword coverage is a rough measure. See [Limitations](#limitations).

Loss curves are saved in `outputs/data/` (`cpt_loss_curve.png`, `sft_loss_curve.png`).

## Repository layout

```
.
├── Assignment_1A_CPT_SFT_L40S.ipynb   # the full pipeline, with outputs
├── Assignment_1A_CPT_SFT_L40S.html    # HTML export of the executed notebook
├── requirements_l40s.txt              # pinned dependencies (torch installed separately)
├── instruction_dataset.jsonl          # final instruction/response pairs
├── domain_corpus/                     # cleaned .txt files from Step 1
└── outputs/                           # created by the notebook
    ├── pdfs/ raw_text/                # downloaded PDFs and raw page-by-page text
    ├── data/                          # Parquet blocks, loss logs and curves, baseline generations
    ├── cpt_model/                     # CPT checkpoint and tokenizer (about 2 GB, not committed)
    └── qlora_adapter_B/               # LoRA adapter (about 4 MB)
```

Adjust the tree to match what you commit. The CPT checkpoint is large; keep it out of Git (use Git LFS or the Hugging Face Hub).

## Quick start

**Requirements:** Linux, an NVIDIA GPU with a CUDA 12 driver, Python 3.11 or newer, internet access for the first run (PDFs and the model are downloaded), and about 15 GB of free disk.

```bash
# 1. Isolated environment (do not use --system-site-packages)
python -m venv .venv && source .venv/bin/activate

# 2. PyTorch first, then everything else
pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -r requirements_l40s.txt

# 3. Check the stack
python -c "import torch, transformers, trl, peft, datasets; print(transformers.__version__, trl.__version__, torch.cuda.is_available())"
# expected: 5.23.0 1.20.0 True

# 4. Register a Jupyter kernel
python -m ipykernel install --user --name l40s --display-name "Python (L40S)"
```

Open the notebook, select **Python (L40S)**, and choose **Restart Kernel and Run All Cells**. Run it top to bottom in one session so every output comes from the same run.

To export the HTML for submission:

```bash
python -m nbconvert --to html Assignment_1A_CPT_SFT_L40S.ipynb
```

### Quick smoke test
Set these before the first cell to run the whole pipeline with only a few training steps (a few minutes), then remove them for the real run:

```python
%env FORCE_PROFILE=cpu_smoke
%env PROJECT_DIR=./smoke
```

## Configuration

The notebook reads these environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen2.5-0.5B` | Base model; the same tokenizer is used in every step |
| `PROJECT_DIR` | `./assignment_1a_outputs` | Where PDFs, data, checkpoints and adapters are written |
| `FORCE_PROFILE` | auto | `a100` (also selected on an L40S), `t4`, or `cpu_smoke` |
| `HF_HOME` | Hugging Face default | Model cache location (put it on a large volume) |
| `CUDA_VISIBLE_DEVICES` | `0` | The notebook is single-GPU by design |

The hardware profile is picked automatically: bf16 support and 30 GB or more of memory selects the large profile (1,024-token blocks, 8 sequences per step); anything smaller falls back to the T4 profile (512-token blocks).

## How each step works

**Step 1: data.** PyMuPDF extracts text page by page. Pages are normalised (page numbers, repeated headers and footers, hyphenation, ligatures, stray private-use glyphs) and cut into logical documents of 8 pages.
Filters, in order: length (at least 150 words), quality (alphabetic ratio of at least 0.70), de-duplication (exact hash and 8-word-shingle Jaccard of at least 0.80), and English only. The quality filter removed the most (7 of 60 documents, 10.4 % of the words).

**Step 2: packing.** Each document becomes `[BOS] tokens [EOS]`. Qwen2.5 has no separate BOS, so `<|endoftext|>` plays both roles. The stream is concatenated and sliced into blocks with no padding.
Documents (not blocks) are split into train, validation and held-out sets, so no passage leaks between them. The held-out split is used only for the Step 5 comparison; a separate validation split monitors training.

**Step 3: model.** The model is loaded in fp32 with gradient checkpointing; bf16 autocast supplies the speed. The architecture audit reports 24 layers, 14 query heads, 2 KV heads, hidden size 896 and head dimension 64.

**Step 4: CPT.** Full-parameter training, learning rate 3e-5 with cosine decay and 10 % warm-up, 2 epochs. The starting loss (about 2.3) confirms the pretrained weights loaded; random initialisation would start near 11.9.
A `LossLogger` callback captures loss at every logging step.

**Step 5: evaluation.** Perplexity is `exp(mean cross-entropy)` over all next-token predictions on the held-out blocks, with no gradients, for both the base and CPT models. Forgetting is checked with three unrelated factual prompts (Retained / Degraded verdicts) and with perplexity on eight general-English sentences.

**B1: instruction data.** Six deterministic rules (acronyms, definitions, section summaries, subject-verb statements, purposes, key-term facts) turn corpus sentences into question and answer pairs. Every answer is a verbatim span of the source text.
Quality gates reject questions, bullet fragments and dangling-pronoun openers. The 80/20 split is group-aware: all pairs sharing an answer land in the same split.
The notebook also includes the exact prompt template for an optional LLM-generated variant.

**B2: QLoRA.** 4-bit NF4 with double quantisation, bf16 compute, LoRA r=16, alpha=32 on `q_proj` and `v_proj`, learning rate 2e-4, 3 epochs, `paged_adamw_8bit`, trained with TRL's `SFTTrainer`.
Chat turns end with `<|endoftext|>` (a token the base model already knows) instead of `<|im_end|>`, and the padding token is set to `<|im_end|>` so the end-of-turn token is not masked out of the loss.

**B3: comparison.** The same three domain prompts go through the base model, the CPT model, the CPT model with the chat template, and the CPT model with the adapter. Held-out response NLL and token F1 are computed on 30 unseen pairs.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ResolutionImpossible` mentioning `torch>=2.6` | The environment's torch is older than 2.6. Install torch 2.6.0 inside the venv as shown above |
| `libcudart.so.12` / `libcusparseLt` not found | The venv was created with `--system-site-packages`. Recreate it without that flag |
| `ValueError: All ufuncs must have type numpy.ufunc` | Mixed system and venv `numpy`/`scipy`. Recreate the venv in isolation |
| `ImportError: Missing packages [...]` | The notebook runs on a kernel outside the venv. Select the kernel registered from the venv |
| `OSError: Can't load the model` | The weights download failed. Run `HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen2.5-0.5B` and check free disk space |
| `RuntimeError: Failed to find C compiler` | No `gcc` in the container. Install one (for example `conda create -p <dir> -c conda-forge gcc_linux-64`) and set `CC` to its path |

The notebook never installs packages itself. A silent `pip install` at run time can replace a working CUDA build of PyTorch.

## Limitations

- **Small corpus.** Seven documents (about 190 k tokens) is enough to show a perplexity gain, but not a large domain shift. Perplexity was measured on 20 blocks.
- **Template-based instructions.** The questions are rule-generated and repetitive, and the answers are copied sentences. The adapter learns the answer format more than new facts.
- **Coarse evaluation.** Keyword coverage uses three prompts and rewards word matches, not correctness. The keyword-based Retained / Degraded verdict is similarly rough.
- **Adapter vs raw CPT.** On the three-prompt keyword check the adapter does not beat raw CPT, even though it improves held-out response NLL and token F1.
- **Short training.** CPT was 38 optimizer steps, so the validation loss shows only two points.
- **Single run, single seed.** No confidence intervals.

Ideas for next steps: an LLM-generated instruction set with human spot checks, mixing 5 to 10 % general text into CPT, a human-written test set, and the optional multi-adapter router with `set_adapter()`.

## Contribution

| Member | Roll no. / ID | Contribution |
|---|---|---|
| _Name 1_ | _ID_ | _e.g. data collection and cleaning (Step 1)_ |
| _Name 2_ | _ID_ | _e.g. tokenisation, packing and CPT (Steps 2 to 4)_ |
| _Name 3_ | _ID_ | _e.g. evaluation (Step 5) and report_ |
| _Name 4_ | _ID_ | _e.g. instruction dataset and QLoRA (Part B)_ |

**Guide:** _Instructor name_

Contributions are welcome through issues and pull requests. Please keep the notebook runnable top to bottom, re-run it before committing so the stored outputs match the code, and do not commit model weights.

## Data and licences

- **Documents:** NIST publications (SP 800-200 draft, SP 800-145, SP 800-144, CSWP 29, SP 1299, SP 800-61 Rev. 2, IR 8062). NIST publications are US-government works; confirm each document's terms before redistributing the PDFs.
- **Model:** [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B), Apache-2.0.
- **Code:** add a licence file for this repository (for example MIT) before publishing.

## Acknowledgements

Built with Hugging Face `transformers`, `trl`, `peft`, `accelerate`, `datasets`, `bitsandbytes`, PyTorch and PyMuPDF.
