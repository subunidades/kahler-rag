# kahler-rag

Local retrieval-augmented generation in PyTorch, with retrieval scores built on Kähler and hyperkähler geometry. Embeddings, vector search and LLM inference run on your machine, with no external APIs.

> **Status: experimental, with a negative result.** The geometry is tested and the pipeline works end to end. On the one corpus benchmarked so far (the Allen Mouse Brain Atlas ontology, 5 seeds), **no geometric mode beat trained cosine similarity**. See [Results](#results).

## Quick start

Requires Python 3 and runs on CUDA, Apple MPS or CPU.

```bash
bash setup.sh
python kahler_rag.py ask . --question "Which retrieval modes are there?"
```

`setup.sh` installs the CPU build of PyTorch (about 200 MB), then the other requirements, then runs both test files. Prefer it to `pip install -r requirements.txt` on a CPU machine: that command pulls the CUDA build, which is several gigabytes.

The first run downloads two models from Hugging Face. After that, add `--offline`. Use `--embed-model` and `--llm` to choose other models or local folders. The embedding size must be divisible by 4. Documents can be `.txt`, `.md`, `.py` or `.hs` files. `path/to/docs` in examples is a placeholder: point the command at a folder that exists.

### Better answers

The default language model (`Qwen2.5-0.5B-Instruct`) is very small and invents details: asked to list the retrieval modes of this repo, it named three and made up a fourth name. `Qwen/Qwen2.5-1.5B-Instruct` listed all four correctly but still garbled two of the four descriptions. It is a larger download and slow on CPU, so expect several minutes per answer:

```bash
python kahler_rag.py ask . --question "Which retrieval modes are there?" --llm Qwen/Qwen2.5-1.5B-Instruct
```

Retrieval and generation fail independently. Check answers against the listed source files.

## Run in GitHub Codespaces from an iPad

Everything works in Safari. The code runs in the Codespace, so nothing is installed on the iPad.

1. Tap **Code → Codespaces → Create codespace on main** (or reopen your existing one). If the Codespaces tab is missing, choose **Request Desktop Website** from Safari's page menu.
2. If no terminal is showing, tap **☰ → Terminal → New Terminal**.
3. Run `bash setup.sh`, then any command in this README. A fresh Codespace has nothing installed, so always start with `setup.sh`.
4. To upload files, long-press in the file explorer and choose **Upload**.

Tips:

- Use landscape, and a hardware keyboard if you have one.
- Keep the tab in the foreground during long runs. For runs of 20+ minutes, start them with `nohup python multiseed.py > multiseed.log 2>&1 &` and follow with `tail -f multiseed.log`, so a dropped connection doesn't kill the job.
- Stop the Codespace when you're done, so it doesn't keep using your allowance.

## How it works

1. Documents are split into overlapping word chunks.
2. A local encoder (`all-MiniLM-L6-v2`) embeds them.
3. Each vector is read as a vector of quaternions and passed through a quaternion-linear head.
4. Chunks are ranked by exact search over the quaternionic Hermitian product `H = Σ conj(q)·d = g + i·ωI + j·ωJ + k·ωK`.
5. A local LLM answers from the top four chunks.

| `--mode` | Score |
|---|---|
| `kahler` (default) | `\|g + i·ωI\|`, Fubini-Study similarity |
| `hyperkahler` | `g` plus learned weights on `ωI, ωJ, ωK` |
| `quaternionic` | `\|H\|`, similarity on quaternionic projective space |
| `cosine` | `g` only (baseline) |

The head commutes with the complex structures I, J, K (right multiplication). It starts as the identity, so before training `hyperkahler` ranks the same as `cosine`.

## Train and evaluate

```bash
python kahler_rag.py train --data pairs_example.jsonl --mode hyperkahler
python kahler_rag.py eval path/to/docs --data my_eval.jsonl
```

- Training saves `head_<mode>.pt`, which `ask` and `eval` load for that mode. Delete it to return to the untrained head. With `--seed N` (N ≠ 0) the file is `head_<mode>_sN.pt`.
- Tune with `--epochs`, `--batch-size`, `--lr`, `--temp` and `--seed`. The seed controls the training shuffle.
- `eval` reports Recall@1, Recall@4, MRR@4 and NDCG@4 over files (ranked by their best chunk), for untrained and trained heads, and never calls the LLM, so it is fast.
- Data formats: see `pairs_example.jsonl` (`{question, passage}`) and `eval_example.jsonl` (`{question, source}`). Train on different questions from the ones you evaluate on.

## Reproduce the benchmark

The benchmark uses the Allen Mouse Brain Atlas structure ontology (public API, about 1,300 brain regions), one text file per region.

```bash
python make_atlas_docs.py     # builds docs/, my_eval.jsonl, my_pairs.jsonl
bash run.sh                   # setup, build, eval untrained, train all modes, eval trained
python multiseed.py           # 5 seeds, mean ± sd and paired differences vs cosine
```

- `make_atlas_docs.py` needs internet. Eval and training structures are disjoint. The `SEED` environment variable changes the split.
- `multiseed.py` accepts seeds as arguments (`python multiseed.py 1 2 3`). Each seed takes about 5 minutes on a 2-core CPU Codespace.
- `run.sh` skips setup if you set `SKIP_SETUP=1`.

## Results

Trained heads, 300 eval questions and 800 training pairs per seed, mean ± sd over 5 seeds (different split and shuffle each seed):

| Mode | R@1 | MRR@4 | NDCG@4 | R@1 diff vs cosine (paired) | Seeds won |
|---|---|---|---|---|---|
| cosine | 0.824 ± 0.018 | 0.888 | 0.908 | n/a | n/a |
| kahler | 0.830 ± 0.014 | 0.890 | 0.912 | +0.006 ± 0.011 | 3/5 |
| hyperkahler | 0.824 ± 0.018 | 0.888 | 0.908 | +0.000 ± 0.007 | 1/5 |
| quaternionic | 0.824 ± 0.017 | 0.890 | 0.908 | −0.000 ± 0.007 | 1/5 |

- **Training helps every mode.** Untrained R@1 is about 0.68 to 0.73 and trained is about 0.80 to 0.85. The learned quaternion-linear head does this, and it helps cosine just as much.
- **The scoring geometry adds nothing measurable on top.** A single 300-question split showed quaternionic ahead by 2 points, which vanished when averaged over splits. Split difficulty moves R@1 by about 5 points, more than any gap between modes, so single-split comparisons are unreliable.
- **The learned Kähler weights stay near zero.** In one head inspected before learning-rate decay was added, `omega` was (−0.030, −0.009, 0.003), so the score is nearly plain cosine.
- **Likely reason (a hypothesis, not tested):** the encoder was never trained to give groups of four dimensions a quaternionic meaning, so the imaginary components mostly carry noise.

Limits of this result: one corpus (short, keyword-heavy entries, where cosine is already strong), one encoder, one head design. It does not show the geometry can never help, for example with long prose, heavily reworded questions or an encoder trained for this structure.

## Scaling test

`eames.py` fits `E + A / N^alpha` to retrieval error (1 − MRR@4) at 100, 200 and 400 training pairs, then predicts the error at 800. A positive miss means the prediction was too pessimistic.

```bash
python make_atlas_docs.py     # default split (seed 0); multiseed.py leaves another one behind
python eames.py --seeds 3 4 5 6 7 --sizes 100 200 400 800
```

| Mode | Error at 800 (mean) | Miss, mean ± sd |
|---|---|---|
| cosine | 0.072 | +10 ± 18% |
| kahler | 0.069 | +12 ± 11% |
| hyperkahler | 0.071 | +10 ± 20% |
| quaternionic | 0.069 | +14 ± 14% |

The fit leans pessimistic, but this is not established: 6 of 20 runs missed the other way. At 800 pairs every seed trains on the same data, so seeds differ only in shuffle order there.

History: a first run (seeds 0–2, sizes 25–800, constant learning rate) missed by +18 to +25%. The 100–800 window was chosen after seeing it. Cosine learning-rate decay was added after a second run, and the table reuses that run's seeds. The decay reduced the seed-to-seed spread at 800 pairs.

## Stress test your own documents

Use 20 or more real files: with only a few, Recall@4 looks perfect no matter what.

1. **Eval questions.** Write `my_eval.jsonl` with at least 50 lines like `{"question": "How do I reset the device?", "source": "manual.txt"}`. Mix easy questions, reworded ones that share few words with the text, and near-duplicate topics.
2. **Training pairs.** Write `my_pairs.jsonl` with a few hundred `{question, passage}` lines, using different questions from the eval set.
3. **Compare untrained, then trained:**
   ```bash
   rm -f head_*.pt && python kahler_rag.py eval docs --data my_eval.jsonl | tee results_untrained.txt
   for m in cosine kahler hyperkahler quaternionic; do python kahler_rag.py train --data my_pairs.jsonl --mode $m; done
   python kahler_rag.py eval docs --data my_eval.jsonl | tee results_trained.txt
   ```
4. **Judge against trained cosine, not untrained.** A gap of one or two questions out of 50 is noise. Repeat over several splits before believing any difference.
5. **Try to break the answers** with the LLM: ask something your documents don't cover (it should say it doesn't know), something with a false assumption, something that needs two files, and the same question worded three ways.

## Files

| File | Purpose |
|---|---|
| `kahler_rag.py` | The whole pipeline |
| `setup.sh` | CPU setup, then runs both test files |
| `run.sh` | Setup, atlas corpus, eval, train, eval |
| `make_atlas_docs.py` | Builds the Allen atlas corpus, eval set and training pairs |
| `multiseed.py` | Multi-seed benchmark with paired comparison |
| `eames.py` | Scaling-law test: predicts error at 800 training pairs from fewer |
| `test_geometry.py` | Checks the identity start, the I, J, K symmetry and the Hermitian components |
| `test_pipeline.py` | Checks scoring modes, gradients, metrics and chunking |
| `pairs_example.jsonl` | Training format |
| `eval_example.jsonl` | Evaluation format |

## License

MIT
