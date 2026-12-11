"""Character-level CNN over hostnames (PyTorch, CPU-friendly).

Each character is embedded, three parallel 1-D convolutions (widths 3, 5, 7) act as learned n-gram
detectors, global max-pooling keeps the strongest match of each, and a small MLP gives the score.
Trained with AdamW and early stopping on validation log-loss.
"""
from __future__ import annotations

import string

import numpy as np
import torch
from torch import nn

ALPHABET = string.ascii_lowercase + string.digits + "-._"
CHAR2ID = {c: i + 2 for i, c in enumerate(ALPHABET)}  # 0 = padding, 1 = any other character
MAX_LEN = 72


def encode(hosts) -> torch.Tensor:
    arr = np.zeros((len(hosts), MAX_LEN), dtype=np.int64)
    for i, h in enumerate(hosts):
        h = h[-MAX_LEN:]  # keep the end: the registered domain and suffix live there
        arr[i, : len(h)] = [CHAR2ID.get(c, 1) for c in h]
    return torch.from_numpy(arr)


class CharCNN(nn.Module):
    def __init__(self, emb: int = 32, ch: int = 96, hidden: int = 96, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(len(ALPHABET) + 2, emb, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb, ch, k, padding=k // 2) for k in (3, 5, 7))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * ch, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)
        mask = (x == 0).unsqueeze(1)
        feats = [torch.relu(c(e)).masked_fill(mask, 0).amax(dim=2) for c in self.convs]
        return self.head(torch.cat(feats, dim=1)).squeeze(1)


def train_cnn(hosts, y, val_hosts, val_y, epochs: int = 6, batch: int = 512, lr: float = 2e-3, seed: int = 0,
              log=print) -> CharCNN:
    torch.manual_seed(seed)
    X, Xv = encode(list(hosts)), encode(list(val_hosts))
    Y = torch.tensor(np.asarray(y), dtype=torch.float32)
    Yv = np.asarray(val_y)
    net = CharCNN()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(X) + batch - 1) // batch))
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss = loss_fn(net(X[idx]), Y[idx])
            loss.backward()
            opt.step()
            sched.step()
        pv = predict_cnn(net, Xv)
        vl = float(-np.mean(Yv * np.log(np.clip(pv, 1e-6, 1)) + (1 - Yv) * np.log(np.clip(1 - pv, 1e-6, 1))))
        log(f"  char-CNN epoch {ep + 1}/{epochs}: validation log-loss {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


@torch.no_grad()
def predict_cnn(net: CharCNN, X, batch: int = 4096) -> np.ndarray:
    if not isinstance(X, torch.Tensor):
        X = encode(list(X))
    net.eval()
    return np.concatenate([torch.sigmoid(net(X[i : i + batch])).numpy() for i in range(0, len(X), batch)])
