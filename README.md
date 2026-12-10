# kahler-rag

Local retrieval-augmented generation in PyTorch, with retrieval scores built on Kähler and hyperkähler geometry. Embeddings, vector search and LLM inference run on your machine, with no external APIs.

> **Status: experimental.** The geometry is tested. Retrieval quality with the real models has not been benchmarked, and no mode is known to beat cosine similarity.

## Commands

Requires Python 3 and runs on CUDA, Apple MPS or CPU. On an iPad, follow the Codespaces steps below.

```bash
pip install -r requirements.txt
python test_geometry.py
python kahler_rag.py ask path/to/docs --question "What does this project do?"
```

The first run downloads two models from Hugging Face. After that, add `--offline`. Use `--embed-model` and `--llm` to choose other models or local folders. The embedding size must be divisible by 4.

Documents can be `.txt`, `.md`, `.py` or `.hs` files.

## Run in GitHub Codespaces from an iPad

Everything works in Safari. The code runs in the Codespace, so nothing is installed on the iPad.

### Set up

1. Check that `.devcontainer/devcontainer.json` is in the repo. The iPad Files app can hide that folder during upload. If it's missing, tap **Add file → Create new file**, enter that path as the name, paste this and commit:

```json
{
  "name": "kahler-rag",
  "image": "mcr.microsoft.com/devcontainers/python:3.12",
  "postCreateCommand": "pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt"
}
```

2. Tap **Code → Codespaces → Create codespace on main**. If the Codespaces tab is missing, choose **Request Desktop Website** from Safari's page menu.
3. Wait for the setup command to finish.

### Run

In the terminal (**☰ → Terminal → New Terminal** if you don't see one), run these one at a time:

```bash
python test_geometry.py
python kahler_rag.py ask . --question "Which retrieval modes are there?"
```

The `.` searches the repo's own files.

### Add your documents

Long-press in the file explorer and create a `docs` folder. Long-press that folder, choose **Upload**, then replace `.` with `docs` in the command.

### Tips

- Use landscape, and a hardware keyboard if you have one.
- To rebuild, tap **☰ → View → Command Palette** and type `Rebuild Container`.
- The first `ask` downloads both models, and answers on CPU will be slow.
- The default language model is very small, so check its answers against the listed sources.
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
python kahler_rag.py train --data pairs.example.jsonl --mode hyperkahler
python kahler_rag.py eval path/to/docs --data my_eval.jsonl
```

Training saves `head.pt`, which `ask` and `eval` load automatically. Delete it to return to the untrained head. The example files only show the format: use many pairs of your own, and evaluate on questions you did not train on.

## Files

| File | Purpose |
|---|---|
| `kahler_rag.py` | The whole pipeline |
| `test_geometry.py` | Checks the identity start, the I, J, K symmetry and the Hermitian components |
| `pairs.example.jsonl` | Training format |
| `eval.example.jsonl` | Evaluation format |

## License

MIT
