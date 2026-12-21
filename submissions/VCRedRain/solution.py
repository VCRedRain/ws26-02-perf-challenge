"""第 3 版：三個階段全部搬到 GPU（PyTorch，維持 float64）。"""

import math

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    # 匯入時先初始化 GPU，這段時間不算進 solve() 的計時
    torch.zeros(1, device=DEVICE)


def _to_gpu(a, dtype):
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=DEVICE, dtype=dtype)


def solve(P, M, grid, coords, steps, dt):
    # 0. 把資料搬上 GPU（這也算在計時內）
    Pt = _to_gpu(P, torch.float64)
    Mt = _to_gpu(M, torch.float64)
    cur = _to_gpu(grid, torch.float64).clone()
    ct = _to_gpu(coords, torch.int64)
    H, W = cur.shape

    # 1. 能量
    S = (Pt @ Mt) @ Pt.T / math.sqrt(Pt.shape[1])
    A = torch.softmax(S, dim=1)          # 內建版本已處理數值穩定
    U = A @ Pt
    energy = (U * U).sum(dim=1)

    # 2. 累加：攤平成一維，用 index_add_ 讓重複座標全部加到
    flat_idx = ct[:, 0] * W + ct[:, 1]
    cur.view(-1).index_add_(0, flat_idx, energy)

    # 3. 擴散：每一步都在 GPU 上對整張網格同時計算
    dt = float(dt)
    for _ in range(int(steps)):
        lap = (torch.roll(cur, 1, 0) + torch.roll(cur, -1, 0)
               + torch.roll(cur, 1, 1) + torch.roll(cur, -1, 1) - 4.0 * cur)
        cur = cur + dt * (0.2 * lap - 0.1 * torch.tanh(cur) + 0.05 * torch.sin(cur))

    # 4. 搬回 CPU，轉成 NumPy float64
    return cur.cpu().numpy(), energy.cpu().numpy()
