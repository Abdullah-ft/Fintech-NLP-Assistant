# 🏦 Fintech Support Assistant: Semantic Search + Fine-Tuned LLM

An end-to-end NLP project: clean banking support text ➜ train word embeddings from scratch ➜ build semantic search ➜ fine-tune a small LLM ➜ combine everything in a working chat app.

👤 **Author:** `Abdullah Khan`  |  📅 **Built:** November 2026  |  🐍 **Python / Google Colab (free T4 GPU)**

> ⚠️ **Important:** the support answers the assistant gives describe a **fictional fintech app** (invented fees, timings, app menus). They are synthetic demo data, **not real banking advice**.

---

## 📑 Table of contents
1. [What this project does](#-what-this-project-does)
2. [Results at a glance](#-results-at-a-glance)
3. [Repository structure](#-repository-structure)
4. [How to run: Task 1 ➜ Task 5](#-how-to-run-task-1--task-5-step-by-step)
5. [Run the app](#-run-the-app)
6. [Experiments and design decisions](#-experiments-and-design-decisions-what-went-wrong-and-how-we-fixed-it)
7. [Limitations](#-limitations)
8. [Assignment checklist](#-assignment-checklist)
9. [Troubleshooting](#-troubleshooting)
10. [Credits and licences](#-credits-and-licences)

---

## 🎯 What this project does

**Domain:** banking / fintech customer support.
**Data:** [Banking77](https://huggingface.co/datasets/PolyAI/banking77), 13,083 real customer questions in 77 categories ("intents") such as `card_arrival`, `lost_or_stolen_card`, `exchange_rate`.

A customer types a question → the system finds similar past questions → picks the right policy → a fine-tuned LLM writes a short, friendly answer.

```mermaid
flowchart LR
    A["Task 1<br/>Clean and explore text"] --> B["Task 2<br/>Word2Vec from scratch"]
    B --> C["Task 3<br/>Semantic search<br/>(Word2Vec + Top2Vec)"]
    D["Task 4<br/>Fine-tune Qwen2.5-1.5B<br/>(Unsloth QLoRA)"] --> E["Task 4b<br/>Fair re-test"]
    C -. "retrieval idea" .-> F
    E --> F["Task 5<br/>App: search + LLM<br/>(hybrid mode)"]
```

---

## 📊 Results at a glance

| Task | What we built | Key result |
|---|---|---|
| 1️⃣ | Cleaning pipeline + EDA on 13,083 questions | 77 intents, 1,135-word vocabulary, Zipf-like word distribution |
| 2️⃣ | Word2Vec (CBOW + Skip-gram) trained from scratch with Gensim | Skip-gram best: 5-NN intent accuracy **0.832** (TF-IDF baseline 0.798) |
| 3️⃣ | Semantic search: own Word2Vec + cosine, and Top2Vec library | Precision@5: TF-IDF 0.745 → Word2Vec 0.811 → **Top2Vec (MiniLM) 0.909** |
| 4️⃣ | Qwen2.5-1.5B fine-tuned with Unsloth QLoRA (486 training pairs) | ROUGE-L **0.129 → 0.688**, semantic similarity **0.522 → 0.808** vs. base model |
| 5️⃣ | Gradio app + retrieval-checked LLM ("hybrid") | Policy routing accuracy **0.63 → 0.94** |

---

## 🗂️ Repository structure

```
fintech-nlp-assistant/
├── README.md                      ← you are here
├── requirements.txt               ← packages for Tasks 1-3
├── notebooks/                     ← run these in Google Colab, in order
│   ├── Task1_Preprocessing.ipynb
│   ├── Task2_Word2Vec.ipynb
│   ├── Task3_Semantic_Search_v2.ipynb
│   ├── Task4_Unsloth_FineTuning_v2.ipynb
│   ├── Task4b_Eval_Fix_bs1.ipynb
│   └── Task5_App_and_RAG_v2.ipynb
├── app/                           ← the working application
│   ├── app.py                     ← Gradio user interface
│   ├── rag_core.py                ← search + LLM logic
│   └── requirements.txt           ← packages for Tasks 4-5 and the app
├── data/
│   ├── banking77_processed.csv    ← cleaned text (Task 1)
│   ├── tokenized_corpus.json      ← tokens per document (Task 1)
│   ├── vocab.json                 ← vocabulary + frequencies (Task 1)
│   └── instruction_dataset.jsonl  ← 486 train / 77 val / 100 test pairs (Task 4)
├── models/
│   ├── word2vec/                  ← trained embeddings + document vectors (Task 2)
│   └── qwen25_banking_lora/       ← fine-tuned LoRA adapter (Task 4)
└── results/                       ← all evaluation tables (CSV / JSON)
```

> 📦 **Adapter download (only if it is not inside `models/`):** `<PASTE HUGGING FACE / DRIVE LINK HERE>`

---

## 🚀 How to run: Task 1 ➜ Task 5 (step by step)

### 🧰 Before you start
- A free **Google account** and [Google Colab](https://colab.research.google.com) (no local setup needed).
- Tasks **4, 4b and 5 need a GPU**: in Colab go to **Runtime ➜ Change runtime type ➜ T4 GPU**.
- Every notebook ends by **downloading a `.zip`**. The next notebook asks you to **upload** it. Keep all zips safe!
- To open a notebook from this repo in Colab: **File ➜ Open notebook ➜ GitHub tab ➜ paste the repo URL ➜ pick the notebook**. (Or download the `.ipynb` and use **Upload**.)
- In every notebook: **Runtime ➜ Run all**, then follow the prompts.

### 🔗 File hand-off between notebooks

| Notebook | ⬆️ Upload when asked | ⬇️ Downloads at the end |
|---|---|---|
| Task 1 | nothing | `task1_outputs.zip` |
| Task 2 | `task1_outputs.zip` | `task2_outputs.zip` |
| Task 3 (v2) | `task2_outputs.zip` | `task3_outputs.zip` |
| Task 4 (v2) | nothing (needs GPU) | `task4_outputs.zip` |
| Task 4b | `task4_outputs.zip` (needs GPU) | `task4_outputs_bs1.zip` |
| Task 5 (v2) | `task4_outputs_bs1.zip` (needs GPU) | `task5_outputs.zip` |

---

### 1️⃣ Task 1: Dataset collection and text preprocessing
📓 `notebooks/Task1_Preprocessing.ipynb`  ⏱️ ~3 min  💻 CPU is fine

**What it does**
- Downloads Banking77 from Hugging Face (13,083 documents, far above the 500 required).
- Cleans text: lowercase, expands contractions (`can't` → `can not`), removes URLs / digits / punctuation.
- Tokenizes (NLTK), removes stopwords but **keeps negations** (`not`, `no`, `nor`, they change meaning), lemmatizes with POS tags.
- Builds the vocabulary (words seen at least twice) and runs EDA: document length histograms, top words, Zipf plot, word cloud, bigrams, intent distribution.

**📤 Produces:** `banking77_processed.csv`, `tokenized_corpus.json`, `vocab.json`

---

### 2️⃣ Task 2: Word2Vec from scratch (Gensim)
📓 `notebooks/Task2_Word2Vec.ipynb`  ⏱️ ~5 min  💻 CPU is fine

**What it does**
- Trains **CBOW and Skip-gram** from random weights (100 dimensions, window 5, 100 epochs).
- Checks meaning: nearest neighbours of banking words, related vs unrelated word pairs.
- Extra test: average the word vectors of a question and classify its intent with 5-NN. Skip-gram **0.832**, CBOW 0.825, TF-IDF baseline 0.798.
- Visualizes embeddings with **PCA and t-SNE** and discusses limitations (small data, short texts, one vector per word, unseen words, 2-D distortion).

**📤 Produces:** Word2Vec models, `doc_embeddings_w2v.npy` (13,083 × 100 document vectors)

---

### 3️⃣ Task 3: Semantic search engine
📓 `notebooks/Task3_Semantic_Search_v2.ipynb`  ⏱️ ~10 min  💻 CPU is fine (takes longer to install)

Two search engines are built and compared on 1,000 queries (a result counts as relevant if it has the same intent):

| Method | Precision@5 | Hit@5 | MRR@5 |
|---|---|---|---|
| TF-IDF baseline | 0.745 | 0.935 | 0.864 |
| **Engine A:** our Word2Vec document vectors + cosine similarity written from scratch | 0.811 | 0.947 | 0.888 |
| **Engine B:** Top2Vec library, MiniLM embeddings (top-5 via `query_documents`) | **0.909** | **0.977** | **0.954** |
| Top2Vec with its default doc2vec (first attempt) ❌ | 0.142 | 0.405 | 0.256 |

Bonus: Top2Vec also discovers topics automatically (268 found, e.g. fees, exchange rate, refunds).

> If you get an import error after installation: **Runtime ➜ Restart session**, then run again *without* the pip cell.

---

### 4️⃣ Task 4: Fine-tune an LLM with Unsloth
📓 `notebooks/Task4_Unsloth_FineTuning_v2.ipynb`  ⏱️ ~15-20 min  🎮 **T4 GPU required**

**What it does**
- **Model:** `Qwen2.5-1.5B-Instruct` (open weights, 4-bit) with **QLoRA** (LoRA r=32), trained with Unsloth.
- **Dataset:** Banking77 has questions but no answers, so we wrote **one support answer per intent (77 answers)**. Training set = 462 banking pairs + 24 "off-topic ➜ polite refusal" pairs = **486 examples** (more than the 300 required), plus 77 validation examples.
- **Training:** 6 epochs, learning rate 2e-4, ~4 minutes on a free T4. Loss converged (validation loss ≈ 0.05).
- **Evaluation:** base model vs fine-tuned model on 100 **unseen** test questions, plus hand-written and off-topic questions.

**📤 Produces:** `qwen25_banking_lora/` (the adapter), `instruction_dataset.jsonl`, evaluation CSVs

---

### 4️⃣b Task 4b: Fair re-evaluation (one question at a time)
📓 `notebooks/Task4b_Eval_Fix_bs1.ipynb`  ⏱️ ~6-8 min  🎮 **T4 GPU required**

In Task 4 some answers contained garbage (stray Chinese words, off-topic text). The *same* glitch appeared at the *same* spot in the base model and in two differently trained models, so it was an **inference problem** (batched, padded generation in fp16 on a T4), not a training problem. Re-generating **one question at a time** removed it (glitch rate 12% ➜ 0%).

| Model | ROUGE-L | Semantic sim. | Routing accuracy* | Glitch rate |
|---|---|---|---|---|
| Base Qwen2.5-1.5B (batched) | 0.129 | 0.522 | 0.44 | 9% |
| Fine-tuned v1 (3 epochs, batched) | 0.347 | 0.602 | n/a | n/a |
| Fine-tuned v2 (batched) | 0.583 | 0.729 | 0.57 | 12% |
| **Fine-tuned v2 (one at a time)** | **0.688** | **0.808** | **0.63** | **0%** |

\*Routing accuracy = did the answer match the correct intent's policy? Base numbers come from the batched run (it also glitched 9% of the time), so the improvement over base is probably slightly overstated.

---

### 5️⃣ Task 5: The app (search + LLM) and final evaluation
📓 `notebooks/Task5_App_and_RAG_v2.ipynb`  ⏱️ ~12 min  🎮 **T4 GPU required**

**What it does**
1. Embeds 10,003 Banking77 *train* queries with MiniLM (test questions stay unseen).
2. For a question: finds the top-5 similar queries, votes the intent, takes that intent's policy.
3. Compares **four answer modes** on 100 unseen questions:

| Mode | How it answers | ROUGE-L | Semantic sim. | Routing |
|---|---|---|---|---|
| `llm` | fine-tuned model alone | 0.688 | 0.808 | 0.63 |
| `rag` | policy pasted into the prompt | 0.562 | 0.758 | 0.61 |
| `retrieval` | returns the retrieved policy text | 0.951 | 0.973 | 0.93 |
| **`hybrid` ⭐** | LLM answers; if it disagrees with retrieval, the policy is used | 0.941 | 0.966 | **0.94** |

4. Off-topic questions ("What is the capital of France?") are refused, using a similarity threshold calibrated on the data (0.66).
5. Launches the Gradio app.

**📤 Produces:** `task5_rag_eval.csv`, `task5_hybrid_sweep.csv`, `task5_generations.json`

---

## 🎮 Run the app

**Option A: in Colab (easiest, uses the GPU)**
Run `Task5_App_and_RAG_v2.ipynb`. At the end the app appears inside the notebook (or as a public `gradio.live` link when Gradio's tunnel works).

**Option B: on your own computer**
```bash
git clone https://github.com/<YOUR_USERNAME>/fintech-nlp-assistant.git
cd fintech-nlp-assistant
pip install -r app/requirements.txt

# Retrieval only (no GPU needed): policy answers from semantic search
python app/app.py --no-llm --data data/instruction_dataset.jsonl

# Full app with the fine-tuned LLM (needs an NVIDIA GPU)
python app/app.py --adapter models/qwen25_banking_lora --data data/instruction_dataset.jsonl --thr 0.66 --agree 0.7
```
Then open the local address printed in the terminal (usually http://127.0.0.1:7860).

**In the app you can:** type a question ➜ choose a mode (`hybrid`, `rag`, `llm`, `retrieval`) ➜ see the answer, the detected intent, and the top-5 similar past questions with their cosine scores.

---

## 🧪 Experiments and design decisions (what went wrong and how we fixed it)

Real projects hit problems. Here is what happened and what was done about it.

| # | Problem | What we found | Fix |
|---|---|---|---|
| 1 | **Top2Vec with default doc2vec scored P@5 = 0.14** | Doc2Vec needs long documents; ours are ~10 words, so vectors were under-trained | Used Top2Vec with the pretrained `all-MiniLM-L6-v2` encoder ➜ P@5 **0.91** |
| 2 | **Fine-tuned model mixed up intents, invented policies** (v1) | Only 3 epochs, loss still falling, Unsloth packing on, no refusal examples | v2: 6 epochs, packing off, LoRA r=32, +24 off-topic refusal examples |
| 3 | **Garbage / Chinese words in answers** | Same glitch in base, v1 and v2 at the same spot ➜ inference bug (batched padded fp16) | Generate one question at a time (Task 4b): glitch rate 12% ➜ 0% |
| 4 | **RAG failed** (policy pasted into the prompt made answers worse) | The adapter was trained on bare questions, so the new prompt format confuses it | Added **hybrid** mode: LLM answers, retrieval verifies and corrects |
| 5 | **Gradio public link unavailable** | Gradio's share tunnel had a certificate error | Notebook falls back to showing the app inside Colab |
| 6 | **No answers in Banking77** | The dataset only has questions + labels | Wrote one synthetic policy answer per intent (clearly labelled as synthetic) |
| 7 | **App retrieval vs Top2Vec library** | Installing Top2Vec and Unsloth together causes package conflicts | The app uses the *same* MiniLM embeddings + cosine directly; the Top2Vec library is used and evaluated in Task 3 |

---

## ⚠️ Limitations

- 🧪 **Synthetic answers.** Policies are invented, and our scores compare against them, so they measure "learned our templates", not real-world correctness. A real system needs the company's real policy documents.
- 🔁 **Circular metric.** The best-looking mode (`retrieval`) simply returns the reference text, so its scores are very high by construction.
- 🤝 **Hybrid ≈ retrieval on routing** (0.94 vs 0.93, one question apart). Hybrid's benefit is natural LLM wording, at the cost of a GPU.
- 🧠 **Small model, small data:** 1.5B parameters, 6 examples per intent, 77 intents only. It sometimes blends two policies.
- 🎚️ **Thresholds** (similarity 0.66, agreement 0.70) were tuned on the same 100 test questions and only 24 off-topic prompts, so they are slightly optimistic.
- 🏷️ **Noisy labels** in Banking77 (some questions carry a questionable intent).
- 🌍 One language (English), greedy decoding, single random seed, 100 test questions.
- 📉 Word2Vec limits: one vector per word, unseen words get no vector, averaging ignores word order.

---

## ✅ Assignment checklist

| Requirement | Where | Done |
|---|---|---|
| Domain dataset with ≥ 500 documents | Task 1: 13,083 Banking77 questions | ✅ |
| Cleaning, tokenization, stopwords, lemmatization, vocabulary | Task 1 | ✅ |
| EDA: word frequencies, document statistics | Task 1 | ✅ |
| Word2Vec (CBOW or Skip-gram) from scratch with Gensim | Task 2 (both) | ✅ |
| Semantic similarity evaluation | Task 2: neighbours, pair tests, 5-NN | ✅ |
| PCA / t-SNE visualization + limitations | Task 2 | ✅ |
| Documents → vectors using own embeddings | Task 3 Engine A | ✅ |
| Cosine similarity, top-5 retrieval with **top2vec** | Task 3 Engine A + Engine B | ✅ |
| Open-weight LLM (1B-3B) | Qwen2.5-1.5B-Instruct | ✅ |
| Instruction dataset ≥ 300 examples | 486 train + 77 val | ✅ |
| Fine-tune with Unsloth LoRA/QLoRA | Task 4 | ✅ |
| Base vs fine-tuned on unseen questions, improvements and limitations | Tasks 4, 4b | ✅ |
| Application | `app/` + Task 5 | ✅ |
| Saved adapter or access instructions | `models/qwen25_banking_lora/` | ✅ |
| README with reproducible setup | this file | ✅ |

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| "No GPU" error | Colab: **Runtime ➜ Change runtime type ➜ T4 GPU**, then run again |
| Import error right after `pip install` | **Runtime ➜ Restart session**, then run from the cell *after* the pip cell |
| Colab disconnected | Re-run from the top; use the zip files you downloaded earlier |
| `Could not create share link` (Gradio) | Normal if Gradio's tunnel is down; the notebook shows the app inline instead. If blank, uncomment the `serve_kernel_port_as_window(7860)` line |
| Stray Chinese words in LLM answers | Generate one question at a time (already done in Task 4b and the app) |
| Top2Vec install is slow | Normal (it builds `hdbscan`); takes a few minutes |

**Environment used:** Google Colab, Tesla T4 (16 GB), Unsloth 2026.11.12, Transformers 5.17.0, PyTorch 2.14.1. Random seeds fixed (42 / 3407).

---

## 📚 Credits and licences

- 📂 **Dataset:** [Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI (CC BY 4.0), Casanueva et al., 2020.
- 🤖 **LLM:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0), loaded via [Unsloth](https://github.com/unslothai/unsloth).
- 🔎 **Embeddings:** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0).
- 📦 **Libraries:** Gensim, Top2Vec, NLTK, scikit-learn, TRL / PEFT, Gradio, Hugging Face Datasets.
- 📝 **Code:** MIT licence.
