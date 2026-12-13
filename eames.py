"""Eames test for kahler-rag: does a scaling law fitted on small training sets
predict retrieval error at a larger one?

For each mode and seed, train the head on N = 25 ... 400 pairs, fit
    error(N) = E + A / N^alpha
and compare its prediction at N = 800 with the measured error.
error = 1 - MRR@4 (or 1 - R@1 with --metric R@1), over files.

Every size gets about the same number of optimizer steps, so N changes how much
data the head sees and not how long it trains. A seed picks which pairs each
size gets (nested subsets) and the shuffle order. The eval set is fixed, and at
the largest N all seeds use the same pairs if the file holds only that many.

Usage (next to kahler_rag.py)
    python make_atlas_docs.py
    python eames.py --seeds 0 1 2
    python eames.py --seeds 0 1 2 --modes cosine quaternionic
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import statistics as st
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers

import kahler_rag as kr

SIZES = [25, 50, 100, 200, 400, 800]      # the last one is held out
LN10 = math.log(10.0)


def fit_shifted(N, loss, iters=300):
    """E + A / N^alpha in log space, 0 < E < min(loss). Same fit as eames_real.py."""
    N = torch.tensor(N, dtype=torch.double)
    loss = torch.tensor(loss, dtype=torch.double)
    x0 = torch.log10(N).mean()
    x = torch.log10(N) - x0
    raw_E = torch.tensor(0.0, dtype=torch.double, requires_grad=True)
    a = torch.tensor(math.log(float(loss.max())), dtype=torch.double, requires_grad=True)
    raw_al = torch.tensor(-1.0, dtype=torch.double, requires_grad=True)

    def predict(xx):
        E = loss.min() * torch.sigmoid(raw_E)
        al = F.softplus(raw_al)
        return E + torch.exp(a - al * LN10 * xx), E, al

    opt = torch.optim.LBFGS([raw_E, a, raw_al], lr=0.5, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = ((torch.log(predict(x)[0]) - torch.log(loss)) ** 2).mean()
        l.backward()
        return l

    opt.step(closure)
    with torch.no_grad():
        def at(n):
            return predict(torch.log10(torch.tensor(float(n), dtype=torch.double)) - x0)[0].item()
        _, E, al = predict(x)
    return at, E.item(), al.item()


def fit_powerlaw(N, loss):
    """C / N^beta (E = 0), least squares in log-log space."""
    x, y = [math.log(n) for n in N], [math.log(v) for v in loss]
    slope, c = st.linear_regression(x, y)
    return lambda n: math.exp(c + slope * math.log(n))


@torch.no_grad()
def error(head, Q, D, mode, names, sources, metric):
    """1 - metric over files. Unlike eval, the source must match a filename exactly."""
    scores = head.score(Q, D, mode)
    ranks = []
    for row, want in zip(scores, sources):
        files = dict.fromkeys(names[i] for i in row.argsort(descending=True).tolist())
        ranks.append(next((r for r, n in enumerate(files, 1) if n == want), None))
    return 1 - kr.metrics(ranks)[metric]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--pairs", default="my_pairs.jsonl")
    ap.add_argument("--eval", default="my_eval.jsonl")
    ap.add_argument("--modes", nargs="+", choices=kr.MODES, default=kr.MODES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="decide these before running")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--metric", choices=["MRR@4", "R@1"], default="MRR@4")
    ap.add_argument("--steps", type=int, default=750, help="optimizer steps per head")
    ap.add_argument("--embed-model", default=kr.EMBED_MODEL)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default="eames_results.json")
    a = ap.parse_args()
    sizes = sorted(set(a.sizes))
    if len(sizes) < 4:
        ap.error("need at least 4 sizes: 3 to fit and 1 to hold out")

    pairs, rows = kr.read_jsonl(a.pairs), kr.read_jsonl(a.eval)
    if len(pairs) < sizes[-1]:
        ap.error(f"{a.pairs} has {len(pairs)} pairs, need {sizes[-1]}")
    chunks = kr.load_chunks(a.docs)
    names = [n for n, _ in chunks]
    sources = [r["source"].replace("\\", "/") for r in rows]
    missing = set(sources) - set(names)
    if missing:
        ap.error(f"eval sources not found in {a.docs}: {sorted(missing)[:3]}")

    # cached results are reused only if data, models, settings and versions all match
    fingerprint = hashlib.sha256(json.dumps(
        [chunks, pairs, rows, a.embed_model, a.steps, a.metric,
         torch.__version__, transformers.__version__,
         Path(kr.__file__).read_text(encoding="utf-8")]).encode()).hexdigest()[:16]
    out = Path(a.out)
    cache = json.loads(out.read_text()) if out.exists() else {}
    done = cache.setdefault(fingerprint, {})

    enc = kr.Encoder(a.embed_model, a.offline)
    D = enc([t for _, t in chunks])
    Q = enc([r["question"] for r in rows])
    q = enc([r["question"] for r in pairs])
    d = enc([r["passage"] for r in pairs])
    dim = enc.model.config.hidden_size

    for mode in a.modes:
        for seed in a.seeds:
            order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed))
            for n in sizes:
                key = f"{mode}|{seed}|{n}"
                if key in done:
                    continue
                torch.manual_seed(seed)
                head = kr.HyperKahlerHead(dim).to(q.device)
                idx = order[:n].to(q.device)
                epochs = max(1, round(a.steps / math.ceil(n / 32)))
                with contextlib.redirect_stdout(io.StringIO()):   # train() prints every epoch
                    kr.train(head, q[idx], d[idx], mode, epochs=epochs)
                done[key] = error(head, Q, D, mode, names, sources, a.metric)
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(cache, indent=2))
                os.replace(tmp, out)                              # never a half-written file
                print(f"{mode:13s} seed {seed}  N={n:<4} error={done[key]:.4f}", flush=True)

    print(f"\nFit on N={sizes[:-1]}, predict N={sizes[-1]}. error = 1 - {a.metric}")
    print("Error is prediction minus actual, as % of actual. Negative means too optimistic.")
    for mode in a.modes:
        shifted, pure, actual = [], [], []
        for seed in a.seeds:
            L = [done[f"{mode}|{seed}|{n}"] for n in sizes]
            if min(L) <= 0:
                print(f"{mode}: seed {seed} has zero error, cannot fit on a log scale")
                continue
            at, E, alpha = fit_shifted(sizes[:-1], L[:-1])
            p1, p2 = at(sizes[-1]), fit_powerlaw(sizes[:-1], L[:-1])(sizes[-1])
            shifted.append(100 * (p1 - L[-1]) / L[-1])
            pure.append(100 * (p2 - L[-1]) / L[-1])
            actual.append(L[-1])
            print(f"{mode:13s} seed {seed}  actual={L[-1]:.4f}  E+A/N^a={p1:.4f} "
                  f"({shifted[-1]:+.1f}%, E={E:.3f}, a={alpha:.2f})  power law={p2:.4f} "
                  f"({pure[-1]:+.1f}%)")
        if len(actual) > 1:
            print(f"{mode:13s} mean miss {st.mean(shifted):+.1f}% (sd {st.stdev(shifted):.1f}), "
                  f"power law {st.mean(pure):+.1f}% (sd {st.stdev(pure):.1f}), "
                  f"actual sd {100 * st.stdev(actual) / st.mean(actual):.1f}% of mean\n")


if __name__ == "__main__":
    main()
