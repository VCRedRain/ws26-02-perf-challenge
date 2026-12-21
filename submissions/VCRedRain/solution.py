
import math

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.zeros(1, device=DEVICE)


def _to_gpu(a, dtype):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=DEVICE, dtype=dtype)


def solve(P, M, grid, coords, steps, dt):
    Pt = _to_gpu(P, torch.float64)
    Mt = _to_gpu(M, torch.float64)
    cur = _to_gpu(grid, torch.float64).clone()
    ct = _to_gpu(coords, torch.int64)
    H, W = cur.shape

    S = (Pt @ Mt) @ Pt.T / math.sqrt(Pt.shape[1])
    A = torch.softmax(S, dim=1)          
    U = A @ Pt
    energy = (U * U).sum(dim=1)

    flat_idx = ct[:, 0] * W + ct[:, 1]
    cur.view(-1).index_add_(0, flat_idx, energy)

    dt = float(dt)
    for _ in range(int(steps)):
        lap = (torch.roll(cur, 1, 0) + torch.roll(cur, -1, 0)
               + torch.roll(cur, 1, 1) + torch.roll(cur, -1, 1) - 4.0 * cur)
        cur = cur + dt * (0.2 * lap - 0.1 * torch.tanh(cur) + 0.05 * torch.sin(cur))

    return cur.cpu().numpy(), energy.cpu().numpy()
