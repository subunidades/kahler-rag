# kahler-rag: extended guide

A step-by-step walkthrough for running everything from a GitHub Codespace in Safari on an iPad. For the short version and the results table, see [README.md](README.md).

Do the steps in order. Copy each command with its copy button and paste it into the Codespace terminal (long-press and choose **Paste**, or **⌘V** on a hardware keyboard). Each step says what a pass looks like.

## Part 1: Set up

### Step 1: Open a Codespace

Tap **Code → Codespaces → Create codespace on main** (or reopen your existing one). If the Codespaces tab is missing, choose **Request Desktop Website** from Safari's page menu. If no terminal is showing, tap **☰ → Terminal → New Terminal**.

### Step 2: Install and self-test

```bash
bash setup.sh
```

This installs the CPU build of PyTorch (about 200 MB), the other requirements, and runs both test files.

**Pass:** the last two lines are `geometry checks passed` and `pipeline checks passed`.

Don't use `pip install -r requirements.txt` on its own. It pulls the multi-gigabyte CUDA build, which a CPU Codespace can't use.

A fresh Codespace has nothing installed, so repeat this step whenever you start a new one. If you ever see `ModuleNotFoundError: No module named 'torch'`, this step didn't run or didn't finish.

### Step 3: Check the pipeline on the repo itself

```bash
python kahler_rag.py ask . --question "Which retrieval modes are there?"
```

**Pass:** four `[n] filename` lines, then an answer. The first run downloads two models (about 90 MB and 1 GB), and the answer takes a few minutes on CPU with nothing printing until it finishes.

The default 0.5B model is small and invents details. Expect it to get the list of modes wrong. That is generation, not retrieval: the source lines above the answer should still point at `README.md` and `kahler_rag.py`.

## Part 2: Benchmark on the Allen atlas

### Step 4: Add the benchmark scripts

If `make_atlas_docs.py`, `multiseed.py` and `run.sh` aren't in the repo yet, upload them: long-press in the file explorer, choose **Upload**, and pick the files.

### Step 5: Build the corpus

```bash
python make_atlas_docs.py
```

**Pass:** it prints `1327 structure files in docs/, 300 eval questions, 800 training pairs` (the counts can differ slightly if Allen updates the ontology). The script needs internet, which Codespaces has. It writes `docs/`, `my_eval.jsonl` and `my_pairs.jsonl`.

If your copy still prints `60 eval questions, 400 training pairs`, it hasn't been patched yet. Run step 8 once and it patches itself, or use the multi-seed run, which patches it automatically.

### Step 6: Score the untrained modes

```bash
rm -f head_*.pt && python kahler_rag.py eval docs --data my_eval.jsonl | tee results_untrained.txt
```

Embedding the 1,327 documents takes a minute or two with nothing printed.

**Pass:** four lines, one per mode. `hyperkahler` should equal `cosine` exactly, because the untrained head is the identity and the extra terms have zero weight. Typical untrained R@1 is 0.68 to 0.77.

### Step 7: Train every mode and score again

```bash
for m in cosine kahler hyperkahler quaternionic; do python kahler_rag.py train --data my_pairs.jsonl --mode $m; done && python kahler_rag.py eval docs --data my_eval.jsonl | tee results_trained.txt
```

**Pass:** four runs of 30 epochs each ending in `saved head_<mode>.pt`, then eight result lines (untrained and trained for each mode). Training loss should drop from about 0.1 to under 0.01.

Higher is better in every column. The question is whether a trained geometric mode beats **trained cosine**. One split can't answer that, which is what the next step is for.

### Step 8: Repeat over several seeds

```bash
nohup python multiseed.py > multiseed.log 2>&1 &
tail -f multiseed.log
```

The `nohup` form keeps running if the tab reloads or the connection drops. Press **Ctrl+C** to stop watching the log (this doesn't stop the job). Check progress any time with `tail -n 20 multiseed.log`.

Each seed builds a different random split, trains all four modes and evaluates. About 5 minutes per seed on a 2-core Codespace, roughly 25 minutes for the default five. Use fewer seeds to shorten it: `python multiseed.py 1 2 3`.

**Pass:** the log ends with two blocks, `=== trained, mean +/- sd` and `=== paired difference vs cosine`. The quiet stretches during `evaluating` are normal.

On first run it also patches `--seed` support into `kahler_rag.py` and `make_atlas_docs.py`. A harmless `DeprecationWarning` about `'count' is passed as positional argument` may appear.

### Step 9: Read the results

| What you see | What it means |
|---|---|
| Trained R@1 is 10+ points above untrained for every mode | The learned head works, whatever the scoring rule |
| A mode's paired diff is within one sd of zero | A tie: the gap is noise |
| A mode wins 4+ of 5 seeds with mean diff well above its sd | A real effect worth confirming with more seeds (`python multiseed.py 6 7 8 9 10`) |
| Untrained R@1 changes by several points between seeds | Split difficulty varies, which is why single splits mislead |

Reference result from the first full run: all geometric modes tied trained cosine, with paired differences of −0.004, −0.004 and −0.000 in R@1 and at most 1 win in 5 seeds.

### Step 10: Look at the learned Kähler weights (optional)

```bash
python -c "import torch; print(torch.load('head_hyperkahler_s5.pt', weights_only=True)['omega'])"
```

The three numbers are the learned weights on the imaginary parts. In the first run they were about −0.030, −0.009 and 0.003: close to zero, so the `hyperkahler` score was nearly plain cosine. Large values with no accuracy gain would need a different explanation.

## Part 3: Your own documents

### Step 11: Add the documents

Long-press in the file explorer, choose **New Folder** and name it `mydocs`. Long-press it, choose **Upload** and pick your files (`.txt`, `.md`, `.py` or `.hs`; other types are ignored). Use 20 or more files: with only a few, Recall@4 looks perfect no matter what. Don't commit private documents to a public repo.

### Step 12: Write the test questions

Long-press an empty spot in the explorer, choose **New File** and name it `own_eval.jsonl`. Add at least 50 lines, one question each, with the file that holds the answer:

```json
{"question": "How do I reset the device?", "source": "manual.txt"}
```

Mix easy questions, reworded ones that share few words with the text, and questions about near-duplicate topics.

### Step 13: Write the training pairs

Make `own_pairs.jsonl` the same way. Each line is a question and the passage that answers it, copied from your documents:

```json
{"question": "What restarts the unit?", "passage": "Hold the power button for ten seconds to reset the device."}
```

Use different questions from step 12. A few hundred pairs is a reasonable goal; very few will just be memorized.

### Step 14: Check your two files

```bash
python -c "
import json, pathlib
read = lambda f: [json.loads(l) for l in open(f) if l.strip()]
e, t = read('own_eval.jsonl'), read('own_pairs.jsonl')
names = [p.as_posix().lower() for p in pathlib.Path('mydocs').rglob('*') if p.is_file()]
print(len(e), 'test questions,', len(t), 'training pairs')
print('missing files:', sorted({r['source'] for r in e if not any(r['source'].lower() in n for n in names)}))
print('reused questions:', len({r['question'] for r in e} & {r['question'] for r in t}))
"
```

**Pass:** no missing files and 0 reused questions. A `JSONDecodeError` means a line is mistyped; check for curly quotes.

### Step 15: Score and train on your documents

```bash
rm -f head_*.pt && python kahler_rag.py eval mydocs --data own_eval.jsonl | tee own_untrained.txt
for m in cosine kahler hyperkahler quaternionic; do python kahler_rag.py train --data own_pairs.jsonl --mode $m; done && python kahler_rag.py eval mydocs --data own_eval.jsonl | tee own_trained.txt
```

With 50 questions, one question is 2 points of R@1, so a gap of one or two questions is noise. Judge against trained cosine, not untrained.

## Part 4: Answers and offline use

### Step 16: Compare sources across modes

Replace `YOUR QUESTION`. This lists the retrieved files and an answer for each mode, so it takes a while:

```bash
for m in cosine kahler hyperkahler quaternionic; do echo "== $m"; python kahler_rag.py ask mydocs --question "YOUR QUESTION" --mode $m; done
```

### Step 17: Try to break the answers

Run this once for each kind of question below:

```bash
python kahler_rag.py ask mydocs --question "YOUR QUESTION" --llm Qwen/Qwen2.5-1.5B-Instruct
```

| Ask | Pass if |
|---|---|
| Something your documents don't cover | It says it doesn't know |
| Something with a false assumption | It corrects the assumption |
| Something that needs two files | Both files are listed |
| The same thing worded three ways | The sources stay consistent |
| An exact number or name | It matches the file |

The 1.5B model needs about 6 GB of RAM in fp32. On a 2-core, 8 GB Codespace it is tight but worked. If you see `Killed`, switch to a 4-core Codespace or stay on the 0.5B model.

### Step 18: Check it runs offline

```bash
HF_HUB_OFFLINE=1 python kahler_rag.py ask mydocs --question "YOUR QUESTION" --offline
```

**Pass:** you get an answer with no downloads. This only works after the models have been downloaded once in this Codespace.

### Step 19: Save results and stop

Long-press each results file (`results_untrained.txt`, `results_trained.txt`, `multiseed.log`) and choose **Download**. Then go to `github.com/codespaces`, tap **⋯** and choose **Stop codespace**.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No module named 'torch'` | Setup didn't run in this Codespace. Run `bash setup.sh` |
| `no readable files in path/to/docs` | `path/to/docs` is a placeholder. Use a real folder, or `.` |
| `bash: [200~python: command not found` | A paste artifact from the terminal. Retype or re-paste the command |
| Terminal silent for minutes | Normal during embedding and generation. Check with `top` in a second terminal: high Python CPU means it is working |
| `Killed` | Out of memory. Use the 0.5B model or a 4-core Codespace |
| `DeprecationWarning: 'count' is passed as positional argument` | Harmless, from the one-time patch in `multiseed.py` |
| `JSONDecodeError` | A mistyped line in a `.jsonl` file, often curly quotes |
| `make_atlas_docs.py` fails on the download | Check internet access and retry. The Allen API may be slow or briefly down |
| Results differ slightly from a previous run | Seed 0 is the default. Use `--seed N` for reproducible variation |
| Codespace slept mid-run | Start long jobs with `nohup ... &` and read the log with `tail` |

## Files

| File | Purpose |
|---|---|
| `kahler_rag.py` | The whole pipeline |
| `setup.sh` | CPU setup, then runs both test files |
| `run.sh` | Setup, atlas corpus, eval, train, eval in one go |
| `make_atlas_docs.py` | Builds the Allen atlas corpus, eval set and training pairs |
| `multiseed.py` | Multi-seed benchmark with paired comparison |
| `test_geometry.py` | Checks the identity start, the I, J, K symmetry and the Hermitian components |
| `test_pipeline.py` | Checks scoring modes, gradients, metrics and chunking |
| `pairs_example.jsonl` | Training format |
| `eval_example.jsonl` | Evaluation format |

## License

MIT
