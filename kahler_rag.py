"""Local RAG in PyTorch with Kahler / hyperkahler retrieval. No external APIs."""
import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # or a local folder
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"                 # or a local folder
MODES = ["cosine", "kahler", "hyperkahler", "quaternionic"]

def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"

# ---------------- geometry ----------------
def hamilton(a, b, mul):
    ar, ax, ay, az = a.unbind(-1)
    br, bx, by, bz = b.unbind(-1)
    return torch.stack([
        mul(ar, br) - mul(ax, bx) - mul(ay, by) - mul(az, bz),
        mul(ar, bx) + mul(ax, br) + mul(ay, bz) - mul(az, by),
        mul(ar, by) - mul(ax, bz) + mul(ay, br) + mul(az, bx),
        mul(ar, bz) + mul(ax, by) - mul(ay, bx) + mul(az, br)], dim=-1)

def hermitian(q, d):
    """H = sum conj(q) d for every query/doc pair -> (Q, D, 4): g, wI, wJ, wK."""
    q = q.view(len(q), -1, 4) * q.new_tensor([1, -1, -1, -1])
    d = d.view(len(d), -1, 4)
    return hamilton(q, d, lambda a, b: a @ b.T)

class HyperKahlerHead(nn.Module):
    """Trainable projection x -> W x with quaternion weights on the LEFT, so it
    commutes with the complex structures I, J, K (right multiplication, the ones
    that match H = conj(q) d).
    Starts as the identity, so untrained it leaves the encoder unchanged."""
    def __init__(self, dim):
        super().__init__()
        assert dim % 4 == 0, "embedding size must be divisible by 4"
        n = dim // 4
        w = torch.zeros(n, n, 4)
        w[..., 0] = torch.eye(n)
        self.w = nn.Parameter(w)
        self.omega = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        q = x.view(len(x), -1, 4)
        out = hamilton(self.w, q, lambda w, x: x @ w.T)
        return F.normalize(out.reshape(len(x), -1), dim=-1)

    def score(self, q, d, mode):
        H = hermitian(self(q), self(d))
        if mode == "cosine":        # real part only
            return H[..., 0]
        if mode == "kahler":        # |<q,d>| in C^2n, Fubini-Study similarity
            return (H[..., :2].square().sum(-1) + 1e-12).sqrt()
        if mode == "hyperkahler":   # g plus learned weights on the three Kahler forms
            return H[..., 0] + H[..., 1:] @ self.omega
        return (H.square().sum(-1) + 1e-12).sqrt()   # quaternionic projective HP^(n-1)

# ---------------- local models ----------------
class Encoder:
    def __init__(self, name, offline):
        from transformers import AutoModel, AutoTokenizer
        kw = {"local_files_only": offline}
        self.tok = AutoTokenizer.from_pretrained(name, **kw)
        self.model = AutoModel.from_pretrained(name, **kw).to(device()).eval()

    @torch.no_grad()
    def __call__(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            t = self.tok(texts[i:i + batch], padding=True, truncation=True,
                         max_length=256, return_tensors="pt").to(device())
            h = self.model(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1)
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)

def generate(question, passages, name, offline):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"local_files_only": offline}
    tok = AutoTokenizer.from_pretrained(name, **kw)
    llm = AutoModelForCausalLM.from_pretrained(name, **kw).to(device()).eval()
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    msgs = [{"role": "system", "content": "Answer only from the context and cite "
             "passages like [1]. If the answer is not there, say you don't know."},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_dict=True, return_tensors="pt").to(device())
    with torch.no_grad():
        out = llm.generate(**inputs, max_new_tokens=300, do_sample=False)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

# ---------------- corpus, search, training ----------------
def load_chunks(root, words=150, overlap=30):
    chunks, root = [], Path(root)
    for p in sorted(root.rglob("*")):
        if p.suffix not in {".txt", ".md", ".py", ".hs"} or not p.is_file():
            continue
        toks = p.read_text(encoding="utf-8", errors="ignore").split()
        name = p.relative_to(root).as_posix()
        for s in range(0, len(toks), words - overlap):
            chunks.append((name, f"{name}: " + " ".join(toks[s:s + words])))
            if s + words >= len(toks):
                break
    if not chunks:
        raise SystemExit(f"no readable files in {root}")
    return chunks

def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]

@torch.no_grad()
def search(head, q, D, mode, k=4):
    return head.score(q, D, mode)[0].topk(min(k, len(D))).indices.tolist()

def train(head, q, d, mode, epochs=30, batch=32, lr=1e-3):
    """InfoNCE: each question should score its own passage above the others."""
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(q), device=q.device).split(batch):
            logits = head.score(q[idx], d[idx], mode) / 0.05
            loss = F.cross_entropy(logits, torch.arange(len(idx), device=q.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}: loss {total / len(q):.4f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["ask", "train", "eval"])
    ap.add_argument("folder", nargs="?", help="documents (ask, eval)")
    ap.add_argument("--question")
    ap.add_argument("--data", help="jsonl: train {question,passage}; eval {question,source}")
    ap.add_argument("--mode", choices=MODES, default="kahler")
    ap.add_argument("--head", default="head.pt")
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--llm", default=LLM_MODEL)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.command != "train" and not a.folder:
        ap.error("this command needs a document folder")
    if a.command == "ask" and not a.question:
        ap.error("ask needs --question")
    if a.command != "ask" and not a.data:
        ap.error("this command needs --data")

    torch.manual_seed(0)
    enc = Encoder(a.embed_model, a.offline)
    head = HyperKahlerHead(enc.model.config.hidden_size).to(device())
    if a.command != "train" and Path(a.head).exists():
        head.load_state_dict(torch.load(a.head, map_location=device(), weights_only=True))

    if a.command == "train":
        rows = read_jsonl(a.data)
        train(head, enc([r["question"] for r in rows]),
              enc([r["passage"] for r in rows]), a.mode)
        torch.save(head.state_dict(), a.head)
        return

    chunks = load_chunks(a.folder)
    D = enc([text for _, text in chunks])
    if a.command == "eval":
        rows = read_jsonl(a.data)
        Q = enc([r["question"] for r in rows])
        for mode in MODES:
            hits = sum(any(r["source"] in chunks[i][0]
                           for i in search(head, Q[n:n + 1], D, mode))
                       for n, r in enumerate(rows))
            print(f"{mode:13s} recall@4 = {hits / len(rows):.2f}")
        return
    ids = search(head, enc([a.question]), D, a.mode)
    for n, i in enumerate(ids, 1):
        print(f"[{n}] {chunks[i][0]}")
    print("\n" + generate(a.question, [chunks[i][1] for i in ids], a.llm, a.offline))

if __name__ == "__main__":
    main()
