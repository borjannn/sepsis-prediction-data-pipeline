"""Sequence models: a small causal GRU or LSTM over each patient's hourly record."""

import numpy as np
import torch
from torch import nn


class Net(nn.Module):
    cell = nn.GRU

    def __init__(self, d, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.rnn = self.cell(hidden, hidden, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.out(self.rnn(self.inp(x))[0]).squeeze(-1)


class LSTM(Net):
    """The same network with an LSTM cell, so the two differ in nothing else."""

    cell = nn.LSTM


class Convolutions(nn.Module):
    """Causal temporal convolutions: each output sees the current and earlier hours only."""

    def __init__(self, d, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.reach = [1, 2, 4, 8]
        self.convs = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, dilation=k) for k in self.reach)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.inp(x).transpose(1, 2)
        for k, conv in zip(self.reach, self.convs, strict=True):
            h = h + self.drop(torch.relu(conv(nn.functional.pad(h, (2 * k, 0)))))
        return self.out(h.transpose(1, 2)).squeeze(-1)


class Attention(nn.Module):
    """A small transformer that may only look back."""

    def __init__(self, d, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.place = nn.Parameter(torch.zeros(400, hidden))
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 2 * hidden, dropout, batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        n = x.shape[1]
        ahead = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
        return self.out(self.body(self.inp(x) + self.place[:n], mask=ahead)).squeeze(-1)


def stays(codes):
    edges = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    return list(zip(edges[:-1], edges[1:], strict=True))


def batches(segments, size, rng=None):
    """Batches of similar-length stays, so little is spent on padding.

    For training (rng given), stays are only sorted within random pools of a few batches. Sorting
    all of them would give every batch one stay length, and length is tied to the sepsis rate, so
    the base rate would jump from batch to batch.
    """
    length = lambda ab: ab[1] - ab[0]  # noqa: E731
    if rng is None:
        s = sorted(segments, key=length)
        return [s[i : i + size] for i in range(0, len(s), size)]
    s = [segments[i] for i in rng.permutation(len(segments))]
    pools = [sorted(s[i : i + 4 * size], key=length) for i in range(0, len(s), 4 * size)]
    groups = [p[i : i + size] for p in pools for i in range(0, len(p), size)]
    return [groups[i] for i in rng.permutation(len(groups))]


def pad(a, group, fill=0.0):
    out = np.full((len(group), max(e - b for b, e in group), *a.shape[1:]), fill, np.float32)
    for i, (b, e) in enumerate(group):
        out[i, : e - b] = a[b:e]
    return torch.from_numpy(out)


def predict(net, X, codes, size=256):
    net.eval()
    out = np.empty(len(X), np.float32)
    with torch.no_grad():
        for g in batches(stays(codes), size):
            p = torch.sigmoid(net(pad(X, g))).numpy()
            for i, (b, e) in enumerate(g):
                out[b:e] = p[i, : e - b]
    return out


def fit(X, y, codes, Xt, yt, codes_t, metric, seed=0, epochs=15, patience=3, log=print, make=Net):
    """y may contain NaN (hour outside the risk set): the hour is seen but not scored."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    net = make(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    segs, best, state, bad = stays(codes), -np.inf, None, 0
    for epoch in range(epochs):
        net.train()
        for g in batches(segs, 64, rng):
            t = pad(y, g, np.nan)
            keep = ~torch.isnan(t)
            if not keep.any():
                continue
            loss = nn.functional.binary_cross_entropy_with_logits(net(pad(X, g))[keep], t[keep])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        value = metric(yt, predict(net, Xt, codes_t))
        log(f"epoch {epoch + 1}: tuning AUROC {value:.4f}", flush=True)
        if value > best + 1e-4:
            best, bad = value, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net
