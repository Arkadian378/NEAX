"""Data-dependent initialisation of the block's fan-in weights (GradMax-style).

NEAX's default block has a zero fan-out (W2 = 0) and a random fan-in (W1). GradMax
(Evci et al., 2022) keeps the zero fan-out but *chooses the fan-in* to maximise the norm of the
gradient that reaches the new fan-out weights at initialisation. This module adapts that idea to
the residual block of NEAX so that the question "is the zero-output block with a random fan-in a
reasonable growth operator?" can be asked inside the same detect-verify-budget-grow pipeline
(``block_init = "gradmax"``). It is an adaptation of the idea, not the authors' implementation.

Derivation. With W2 = 0 the gradient w.r.t. W2 is  dL/dW2 = sum_x g(x) a(x)^T  where
g = dL/dh is the loss gradient at the block output and a = GELU(W1 u + b1), u = LN(h). Linearising
GELU(z) ~ z/2 around 0 and b1 = 0 gives  dL/dW2 ~ (1/2) C W1^T  with  C = sum_x g(x) u(x)^T (d x d).
Maximising ||C W1^T||_F over W1 with orthonormal rows is solved by the top-m right singular vectors
of C. Rows are scaled to the norm of PyTorch's default Linear initialisation (1/sqrt(3)).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .utils import eval_mode


def gradmax_fanin(model, block, x: torch.Tensor, y: torch.Tensor) -> float:
    """Overwrite ``block.mlp_in`` with the SVD-based fan-in. Returns the top singular value of C.

    ``block`` must not be inserted yet; ``model`` is the current network (earlier blocks included).
    The fan-out (mlp_out) is left untouched: zero for ``zero_out``, default for the other variants.
    """
    if len(x) == 0:
        return float("nan")
    m, d = block.mlp_in.weight.shape
    with eval_mode(model), torch.enable_grad():
        h = model.embed(x).detach().requires_grad_(True)
        loss = F.cross_entropy(model.head(h), y)       # no dropout: eval mode
        (g,) = torch.autograd.grad(loss, h)
    with torch.no_grad():
        u = F.layer_norm(h.detach(), (d,))             # LN without affine: same as the block's initial LN
        C = g.T @ u                                    # (d, d)
        _, S, Vh = torch.linalg.svd(C)
        k = min(m, Vh.shape[0])
        W1 = block.mlp_in.weight.data.clone()
        W1[:k] = Vh[:k] * (1.0 / 3.0 ** 0.5)           # rows beyond rank(C) keep their default init
        block.mlp_in.weight.copy_(W1)
        block.mlp_in.bias.zero_()
    return float(S[0])
