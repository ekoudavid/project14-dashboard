"""Recurrent-network forecaster used in Activities 5-7 (same design as notebooks/05_deep_learning_ensemble.ipynb).

fit_predict(df, train_end, cell="LSTM", extra=False, seed=0) returns {month: forecast} for the 12 months after train_end.
df must be the merged monthly table indexed by date (columns air_arrivals, airport_closed, covid_period,
google_trends_uganda_travel, ugx_per_usd).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

LOOK, HMAX = 18, 12
torch.set_num_threads(1)


class Net(nn.Module):
    def __init__(self, n_in, cell, hidden=16):
        super().__init__()
        self.rnn = (nn.GRU if cell == "GRU" else nn.LSTM)(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, HMAX)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def _prep(df):
    ly = np.log(df["air_arrivals"].astype(float).clip(lower=1)).values
    closed = df["airport_closed"].astype(bool).values
    lyn = np.where(closed, np.nan, ly)
    idx = df.index
    gt = np.log(df["google_trends_uganda_travel"].astype(float)).values
    lfx = np.log(df["ugx_per_usd"].astype(float))
    fxy = (lfx - lfx.shift(12)).fillna(0).values
    return ly, lyn, closed, idx, gt, fxy


def fit_predict(df, train_end, cell="LSTM", extra=False, seed=0, epochs=300):
    ly, lyn, closed, idx, gt, fxy = _prep(df)
    te = int(np.where(idx == pd.Timestamp(train_end))[0][0])
    tr = lyn[:te + 1]
    mu, sd = np.nanmean(tr), np.nanstd(tr)
    z = (lyn - mu) / sd
    miss = np.isnan(z).astype(float)
    z = np.nan_to_num(z, nan=0.0)
    ch = [z, miss, np.sin(2 * np.pi * idx.month / 12), np.cos(2 * np.pi * idx.month / 12), df["covid_period"].values.astype(float)]
    if extra:
        g = gt[:te + 1]
        ch += [(gt - g.mean()) / g.std(), fxy / (np.std(fxy[:te + 1]) + 1e-9)]
    X = np.stack(ch, 1).astype(np.float32)
    xs, ys, ms = [], [], []
    for o in range(LOOK - 1, te):
        if closed[o]:
            continue
        tgt, msk = np.zeros(HMAX, np.float32), np.zeros(HMAX, np.float32)
        for k in range(1, HMAX + 1):
            t = o + k
            if t <= te and not closed[t]:
                tgt[k - 1], msk[k - 1] = ly[t] - ly[o], 1
        if msk.sum():
            xs.append(X[o - LOOK + 1:o + 1]); ys.append(tgt); ms.append(msk)
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(X.shape[1], cell)
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
    xs, ys, ms = map(torch.tensor, (np.array(xs), np.array(ys), np.array(ms)))
    for _ in range(epochs):
        opt.zero_grad()
        loss = (((net(xs) - ys) ** 2) * ms).sum() / ms.sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        g = net(torch.tensor(X[te - LOOK + 1:te + 1][None]))[0].numpy()
    return {idx[te] + pd.DateOffset(months=k): float(np.exp(ly[te] + g[k - 1])) for k in range(1, HMAX + 1)}
