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

## Stress test, step by step

Do these in order. Copy each command with its copy button and paste it into the Codespace terminal.

### Step 1: Check the code

```bash
git pull && bash setup.sh
```

**Pass:** you see `geometry checks passed` and `pipeline checks passed`.

### Step 2: Add your documents

1. Long-press in the file explorer, choose **New Folder** and name it `docs`.
2. Long-press `docs`, choose **Upload** and pick your files (`.txt`, `.md`, `.py` or `.hs`; other types are ignored).

Use 20 or more files: with only a few, Recall@4 looks perfect no matter what. Don't commit private documents to a public repo.

### Step 3: Write test questions

Long-press an empty spot in the explorer, choose **New File** and name it `my_eval.jsonl`. Add at least 50 lines, one question each, with the file that holds the answer:

```json
{"question": "How do I reset the device?", "source": "manual.txt"}
```

Mix easy questions, reworded ones that share few words with the text, and questions about near-duplicate topics.

### Step 4: Write training pairs

Make `my_pairs.jsonl` the same way. Each line is a question and the passage that answers it, copied from your documents:

```json
{"question": "What restarts the unit?", "passage": "Hold the power button for ten seconds to reset the device."}
```

Don't reuse questions from step 3. A few hundred pairs is a reasonable goal; very few will just be memorized.

### Step 5: Check your two files

```bash
python -c "
import json, pathlib
read = lambda f: [json.loads(l) for l in open(f) if l.strip()]
e, t = read('my_eval.jsonl'), read('my_pairs.jsonl')
names = [p.as_posix().lower() for p in pathlib.Path('docs').rglob('*') if p.is_file()]
print(len(e), 'test questions,', len(t), 'training pairs')
print('missing files:', sorted({r['source'] for r in e if not any(r['source'].lower() in n for n in names)}))
print('reused questions:', len({r['question'] for r in e} & {r['question'] for r in t}))
"
```

**Pass:** no missing files and 0 reused questions. A `JSONDecodeError` means a line is mistyped; check for curly quotes.

### Step 6: Score the untrained modes

```bash
rm -f head_*.pt && python kahler_rag.py eval docs --data my_eval.jsonl | tee results_untrained.txt
```

`hyperkahler` should match `cosine` here.

### Step 7: Train every mode and score again

```bash
for m in cosine kahler hyperkahler quaternionic; do python kahler_rag.py train --data my_pairs.jsonl --mode $m; done && python kahler_rag.py eval docs --data my_eval.jsonl | tee results_trained.txt
```

Higher is better in every column. The geometry earns its place only if a trained geometric mode beats **trained cosine**. A gap of one or two questions out of 50 is probably noise.

### Step 8: Compare sources across modes

Replace `YOUR QUESTION`. This lists the retrieved files and an answer for each mode, so it takes a while:

```bash
for m in cosine kahler hyperkahler quaternionic; do echo "== $m"; python kahler_rag.py ask docs --question "YOUR QUESTION" --mode $m; done
```

### Step 9: Try to break the answers

Run this once for each kind of question below:

```bash
python kahler_rag.py ask docs --question "YOUR QUESTION" --llm Qwen/Qwen2.5-1.5B-Instruct
```

| Ask | Pass if |
|---|---|
| Something your documents don't cover | It says it doesn't know |
| Something with a false assumption | It corrects the assumption |
| Something that needs two files | Both files are listed |
| The same thing worded three ways | The sources stay consistent |
| An exact number or name | It matches the file |

### Step 10: Check it runs offline

```bash
HF_HUB_OFFLINE=1 python kahler_rag.py ask docs --question "YOUR QUESTION" --offline
```

**Pass:** you get an answer with no downloads.

### Step 11: Save results and stop

Long-press `results_untrained.txt` and `results_trained.txt` and choose **Download**. Then go to `github.com/codespaces`, tap **⋯** and choose **Stop codespace**.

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
