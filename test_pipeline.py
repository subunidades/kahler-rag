import tempfile
from pathlib import Path
import torch
from kahler_rag import HyperKahlerHead, MODES, load_chunks, metrics

torch.manual_seed(0)
q, d = torch.randn(3, 16), torch.randn(5, 16)

for mode in MODES:
    head = HyperKahlerHead(16)
    s = head.score(q, d, mode)
    assert s.shape == (3, 5) and torch.isfinite(s).all()
    s[:, 0].sum().backward()
    assert head.w.grad.abs().sum() > 0, mode
    if mode == "hyperkahler":
        assert head.omega.grad.abs().sum() > 0
        assert torch.allclose(s, head.score(q, d, "cosine"))

assert metrics([1, 2, None, 9])["R@1"] == 0.25
assert metrics([1, 2, None, 9])["MRR@4"] == 0.375

with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "empty.txt").write_text("")
    Path(tmp, "short.md").write_text("two\nwords")
    assert load_chunks(tmp) == [("short.md", "two\nwords")]
    Path(tmp, "long.txt").write_text(" ".join(map(str, range(25))))
    parts = [t.split() for n, t in load_chunks(tmp, 10, 3) if n == "long.txt"]
    assert parts[0][-3:] == parts[1][:3] and parts[-1][-1] == "24"
print("pipeline checks passed")
