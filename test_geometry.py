import torch
from kahler_rag import HyperKahlerHead, hermitian, hamilton

torch.manual_seed(0)
x, y = torch.randn(3, 16), torch.randn(5, 16)

def right(unit, v):  # complex structures I, J, K
    q = v.view(len(v), -1, 4)
    u = torch.eye(4)[unit].expand_as(q)
    return hamilton(q, u, torch.mul).reshape(v.shape)

head = HyperKahlerHead(16)
assert torch.allclose(head(x), torch.nn.functional.normalize(x, dim=-1), atol=1e-6)
with torch.no_grad():
    head.w += 0.3 * torch.randn_like(head.w)
for unit in (1, 2, 3):
    assert torch.allclose(head(right(unit, x)), right(unit, head(x)), atol=1e-5)
H = hermitian(x, y)
assert torch.allclose(H[..., 0], x @ y.T, atol=1e-5)
for unit in (1, 2, 3):
    assert torch.allclose(H[..., unit], right(unit, x) @ y.T, atol=1e-5)
print("geometry checks passed")
