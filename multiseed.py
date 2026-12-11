"""Repeat the atlas experiment over several seeds and report mean +/- sd per mode.

Usage:  python multiseed.py            (seeds 1-5)
        python multiseed.py 1 2 3      (chosen seeds)

Each seed uses a different random train/eval split AND a different training shuffle.
On first run it patches --seed into kahler_rag.py and SEED into make_atlas_docs.py
(idempotent; safe to run repeatedly).
"""
import os, re, statistics as st, subprocess, sys
from pathlib import Path

MODES = ["cosine", "kahler", "hyperkahler", "quaternionic"]
KEYS = ["R@1", "MRR@4", "NDCG@4"]


def patch():
    p = Path("kahler_rag.py")
    s = p.read_text()
    if "--seed" not in s:
        s = s.replace('    ap.add_argument("--offline", action="store_true")\n',
                      '    ap.add_argument("--offline", action="store_true")\n'
                      '    ap.add_argument("--seed", type=int, default=0)\n', 1)
        s = s.replace("torch.manual_seed(0)\n    enc", "torch.manual_seed(a.seed)\n    enc", 1)
        old = 'return Path(a.head or f"head_{mode}.pt")'
        new = ('return Path(a.head or (f"head_{mode}.pt" if a.seed == 0 '
               'else f"head_{mode}_s{a.seed}.pt"))')
        assert old in s, "kahler_rag.py differs from expected; patch by hand"
        s = s.replace(old, new, 1)
        assert "--seed" in s and "a.seed" in s
        p.write_text(s)
        print("patched kahler_rag.py")
    p = Path("make_atlas_docs.py")
    s = p.read_text()
    if "SEED" not in s:
        s = s.replace("import json, random,", "import json, os, random,", 1)
        s = re.sub(r"N_EVAL, N_TRAIN = \d+, \d+",
                   'N_EVAL, N_TRAIN = 300, 800\nSEED = int(os.environ.get("SEED", "0"))', s, 1)
        assert "random.Random(0)" in s, "make_atlas_docs.py differs; patch by hand"
        s = s.replace("random.Random(0)", "random.Random(SEED)", 1)
        p.write_text(s)
        print("patched make_atlas_docs.py")


def run(cmd, env=None):
    r = subprocess.run(cmd, text=True, capture_output=True, env=env)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    patch()
    seeds = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 5]
    py = sys.executable
    res = {m: {k: [] for k in KEYS} for m in MODES}
    for s in seeds:
        print(f"--- seed {s}: building split", flush=True)
        run([py, "make_atlas_docs.py"], env=dict(os.environ, SEED=str(s)))
        for m in MODES:
            print(f"--- seed {s}: training {m}", flush=True)
            run([py, "kahler_rag.py", "train", "--data", "my_pairs.jsonl",
                 "--mode", m, "--seed", str(s)])
        print(f"--- seed {s}: evaluating", flush=True)
        out = run([py, "kahler_rag.py", "eval", "docs", "--data", "my_eval.jsonl",
                   "--seed", str(s)])
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > 2 and parts[1] == "trained":
                vals = dict(kv.split("=") for kv in parts[2:])
                for k in KEYS:
                    res[parts[0]][k].append(float(vals[k]))
        print(out.strip(), flush=True)

    def ms(x):
        return f"{st.mean(x):.3f} +/- {st.stdev(x) if len(x) > 1 else 0:.3f}"

    print(f"\n=== trained, mean +/- sd over {len(seeds)} seeds ===")
    for m in MODES:
        print(f"{m:13s} " + "  ".join(f"{k}={ms(res[m][k])}" for k in KEYS))
    print("\n=== paired difference vs cosine (same seed), mean +/- sd; > 0 means better ===")
    for m in MODES[1:]:
        d = [a - b for a, b in zip(res[m]["R@1"], res["cosine"]["R@1"])]
        print(f"{m:13s} R@1 diff = {ms(d)}   wins {sum(x > 0 for x in d)}/{len(d)} seeds")


if __name__ == "__main__":
    main()
