# kahler-rag

Local retrieval-augmented generation in PyTorch, with retrieval scores built on Kähler and hyperkähler geometry. Embeddings, vector search and LLM inference run on your machine, with no external APIs.

> **Status: experimental.** The geometry is tested. It runs in GitHub Codespaces, but retrieval quality has not been benchmarked, and no mode is known to beat cosine similarity.

## Commands

Requires Python 3 and runs on CUDA, Apple MPS or CPU. On an iPad, follow the Codespaces steps below.

```bash
pip install -r requirements.txt
python test_geometry.py
python test_pipeline.py
python kahler_rag.py ask path/to/docs --question "What does this project do?"
```

The first run downloads two models from Hugging Face. After that, add `--offline`. Use `--embed-model` and `--llm` to choose other models or local folders. The embedding size must be divisible by 4.

Documents can be `.txt`, `.md`, `.py` or `.hs` files.

## Run in GitHub Codespaces from an iPad

Everything works in Safari. The code runs in the Codespace, so nothing is installed on the iPad.

### Set up and run

1. Tap **Code → Codespaces → Create codespace on main** (or reopen your existing one). If the Codespaces tab is missing, choose **Request Desktop Website** from Safari's page menu.
2. If no terminal is showing, tap **☰ → Terminal → New Terminal**.
3. Copy this line with the copy button:

```bash
git pull && bash setup.sh && python kahler_rag.py ask . --question "Which retrieval modes are there?"
```

4. Tap inside the terminal, then press **⌘V** on a hardware keyboard, or long-press and choose **Paste**. Allow pasting if Safari asks.
5. Press **return**.

The line pulls the latest files, installs the requirements with the CPU build of PyTorch, runs both test files, then asks about the repo's own files.

### Better answers

The default language model is very small and can invent details. A larger one did better in a Codespace, but is a bigger download and slower:

```bash
python kahler_rag.py ask . --question "Which retrieval modes are there?" --llm Qwen/Qwen2.5-1.5B-Instruct
```

Check answers from either model against the listed files.

### Add your documents

Long-press in the file explorer and create a `docs` folder. Long-press that folder, choose **Upload**, then replace `.` with `docs` in the command.

### Tips

- Use landscape, and a hardware keyboard if you have one.
- The first `ask` downloads both models, and answers on CPU will be slow.
- Stop the Codespace when you're done, so it doesn't keep using your allowance.

## How it works

1. Documents are split into overlapping word chunks.
2. A local encoder (`all-MiniLM-L6-v2`) embeds them.
3. Each vector is read as a vector of quaternions and passed through a quaternion-linear head.
4. Chunks are ranked by exact search over the quaternionic Hermitian product `H = Σ conj(q)·d = g + i·ωI + j·ωJ + k·ωK`.
5. A local LLM (`Qwen2.5-0.5B-Instruct`) answers from the top four chunks.

| `--mode` | Score |
|---|---|
| `kahler` (default) | `\|g + i·ωI\|`, Fubini-Study similarity |
| `hyperkahler` | `g` plus learned weights on `ωI, ωJ, ωK` |
| `quaternionic` | `\|H\|`, similarity on quaternionic projective space |
| `cosine` | `g` only (baseline) |

The head commutes with the complex structures I, J, K (right multiplication). It starts as the identity, so before training `hyperkahler` ranks the same as `cosine`.

## Train and evaluate

```bash
python kahler_rag.py train --data pairs*example.jsonl --mode hyperkahler
python kahler_rag.py eval path/to/docs --data my_eval.jsonl
```

Training saves `head_<mode>.pt`, which `ask` and `eval` load for that mode. Delete it to return to the untrained head. Tune with `--epochs`, `--batch-size`, `--lr` and `--temp`.

`eval` reports Recall@1, Recall@4, MRR@4 and NDCG@4 over files (ranked by their best chunk), for untrained and trained heads. The example files only show the format: use many pairs of your own, and evaluate on questions you did not train on.

## Stress test

Test retrieval first, then answers. Put your own files in `docs`, ideally 20 or more: with only a few files, Recall@4 looks perfect no matter what.

### 1. Compare the four modes

Create `my_eval.jsonl` with at least 50 lines like this, using real filenames:

```json
{"question": "How do I reset the device?", "source": "manual.txt"}
```

Include easy questions, reworded ones that share few words with the text, and near-duplicate topics.

```bash
python kahler_rag.py eval docs --data my_eval.jsonl
```

### 2. Train, then compare again

Create `my_pairs.jsonl` in the same format as the pairs example, using different questions from your eval set. This trains every mode and re-scores:

```bash
for m in cosine kahler hyperkahler quaternionic; do python kahler_rag.py train --data my_pairs.jsonl --mode $m; done && python kahler_rag.py eval docs --data my_eval.jsonl
```

The geometry earns its place only if it beats **trained cosine**, not just untrained cosine. A gap of one or two questions out of 50 is probably noise.

### 3. Try to break the answers

```bash
python kahler_rag.py ask docs --question "YOUR QUESTION" --llm Qwen/Qwen2.5-1.5B-Instruct
```

- Ask something your documents don't cover. It should say it doesn't know.
- Ask something with a false assumption and see whether it corrects you.
- Ask something that needs two files and check that both are listed.
- Ask the same thing three ways and check that the sources stay consistent.

## Files

| File | Purpose |
|---|---|
| `kahler_rag.py` | The whole pipeline |
| `setup.sh` | Codespaces setup |
| `test_geometry.py` | Checks the identity start, the I, J, K symmetry and the Hermitian components |
| `test_pipeline.py` | Checks scoring modes, gradients, metrics and chunking |
| `pairs_example.jsonl` | Training format |
| `eval_example.jsonl` | Evaluation format |

## License

MIT
