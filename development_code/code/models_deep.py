"""Deep-learning baselines re-implemented for the per-microservice anomaly-prediction task."""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)
DEV = "cpu"
SEED = 0


class WindowSource:
    """Gathers (W, F) windows ending at minute t for service n from a (T, N, F) tensor."""

    def __init__(self, Z, W=30):
        self.Z = torch.from_numpy(np.clip(Z, -10, 30) / 5.0).float()
        self.W = W
        self.off = torch.arange(-W + 1, 1)

    def get(self, t, n):
        t = torch.as_tensor(t); n = torch.as_tensor(n)
        tt = (t[:, None] + self.off[None]).clamp(min=0)
        return self.Z[tt, n[:, None]]                      # (B, W, F)

    def future(self, t, n, j, H):
        t = torch.as_tensor(t); n = torch.as_tensor(n)
        tt = (t[:, None] + torch.arange(1, H + 1)[None]).clamp(max=self.Z.shape[0] - 1)
        return self.Z[tt, n[:, None], j]                   # (B, H)


def batches(idx, bs, shuffle, rng=None):
    order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
    for i in range(0, len(idx), bs):
        yield order[i:i + bs]


def _fit(model, loss_fn, src, t, n, extra, epochs, bs=1024, lr=2e-3, seed=None):
    seed = SEED if seed is None else seed
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for b in batches(t, bs, True, rng):
            x = src.get(t[b], n[b])
            loss = loss_fn(model, x, b, extra)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(b)
        print(f"    epoch {ep+1}/{epochs} loss={tot/len(t):.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def _score(fn, src, t, n, bs=8192):
    out = []
    for i in range(0, len(t), bs):
        out.append(fn(src.get(t[i:i + bs], n[i:i + bs])).cpu().numpy())
    return np.concatenate(out)


# ---------------- LSTM forecaster (Hundman et al., KDD'18 style; forecast-then-threshold) -------------
class LSTMForecaster(nn.Module):
    def __init__(self, F, H, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(F, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hid, H)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1])


def run_lstm_forecast(src, j_rt, H, tr, va, te, epochs=5):
    m = LSTMForecaster(src.Z.shape[2], H)
    def loss(model, x, b, ex):
        return nn.functional.mse_loss(model(x), src.future(tr[0][b], tr[1][b], j_rt, H))
    _fit(m, loss, src, tr[0], tr[1], None, epochs)
    f = lambda x: m(x).max(1).values
    return _score(f, src, *va), _score(f, src, *te)


# ---------------- LSTM autoencoder (Malhotra et al. 2016; used by Al-Omari et al. 2025 on Alibaba) ------
class LSTMAE(nn.Module):
    def __init__(self, F, hid=64, lat=16):
        super().__init__()
        self.enc = nn.LSTM(F, hid, batch_first=True); self.to_lat = nn.Linear(hid, lat)
        self.dec = nn.LSTM(lat, hid, batch_first=True); self.out = nn.Linear(hid, F)

    def forward(self, x):
        h, _ = self.enc(x); z = self.to_lat(h[:, -1])
        d, _ = self.dec(z[:, None].repeat(1, x.shape[1], 1))
        return self.out(d)


def run_lstm_ae(src, tr_normal, va, te, epochs=5):
    m = LSTMAE(src.Z.shape[2])
    _fit(m, lambda model, x, b, ex: nn.functional.mse_loss(model(x), x), src, *tr_normal, None, epochs)
    f = lambda x: ((m(x) - x) ** 2).mean((1, 2))
    return _score(f, src, *va), _score(f, src, *te)


# ---------------- USAD (Audibert et al., KDD'20) --------------------------------------------------------
class USAD(nn.Module):
    def __init__(self, D, lat=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, D // 2), nn.ReLU(), nn.Linear(D // 2, D // 4), nn.ReLU(), nn.Linear(D // 4, lat), nn.ReLU())
        mk = lambda: nn.Sequential(nn.Linear(lat, D // 4), nn.ReLU(), nn.Linear(D // 4, D // 2), nn.ReLU(), nn.Linear(D // 2, D), nn.Sigmoid())
        self.dec1, self.dec2 = mk(), mk()


def run_usad(src, tr_normal, va, te, epochs=5, alpha=0.5, beta=0.5, bs=1024, seed=0):
    W, F = src.W, src.Z.shape[2]
    D = W * F
    m = USAD(D)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    o1 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec1.parameters()))
    o2 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec2.parameters()))
    prep = lambda x: torch.sigmoid(x.reshape(len(x), -1))       # map to (0,1) for the sigmoid decoders
    t, n = tr_normal
    for ep in range(epochs):
        k = ep + 1
        for b in batches(t, bs, True, rng):
            x = prep(src.get(t[b], n[b]))
            z = m.enc(x); w1 = m.dec1(z); w2 = m.dec2(z); w3 = m.dec2(m.enc(w1))
            l1 = 1 / k * ((x - w1) ** 2).mean() + (1 - 1 / k) * ((x - w3) ** 2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            z = m.enc(x); w1 = m.dec1(z); w2 = m.dec2(z); w3 = m.dec2(m.enc(w1))
            l2 = 1 / k * ((x - w2) ** 2).mean() - (1 - 1 / k) * ((x - w3) ** 2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
        print(f"    epoch {ep+1}/{epochs} l1={l1.item():.4f} l2={l2.item():.4f}", flush=True)

    def f(x):
        x = prep(x); w1 = m.dec1(m.enc(x)); w3 = m.dec2(m.enc(w1))
        return alpha * ((x - w1) ** 2).mean(1) + beta * ((x - w3) ** 2).mean(1)
    with torch.no_grad():
        return _score(f, src, *va), _score(f, src, *te)


# ---------------- Seer (Gan et al., ASPLOS'19): CNN + LSTM classifier of upcoming QoS violations -------
class Seer(nn.Module):
    def __init__(self, F, hid=64):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(F, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(32, hid, batch_first=True)
        self.head = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(h[:, -1]).squeeze(1)


def run_seer(src, tr, ytr, va, te, epochs=5):
    m = Seer(src.Z.shape[2])
    pw = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-4))
    yt = torch.from_numpy(ytr.astype(np.float32))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw.clamp(max=50))
    _fit(m, lambda model, x, b, ex: lossf(model(x), yt[b]), src, *tr, None, epochs)
    return _score(m, src, *va), _score(m, src, *te)


# ---------------- Sinan (Zhang et al., ASPLOS'21): CNN latency predictor + Boosted-Trees violation model
class SinanCNN(nn.Module):
    def __init__(self, F, H, lat=32):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(F, 64, 3, padding=1), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
                                 nn.AdaptiveAvgPool1d(4))
        self.lat = nn.Sequential(nn.Flatten(), nn.Linear(256, lat), nn.ReLU())
        self.head = nn.Linear(lat, H)

    def latent(self, x):
        return self.lat(self.cnn(x.transpose(1, 2)))

    def forward(self, x):
        return self.head(self.latent(x))


def run_sinan_cnn(src, j_rt, H, tr, sets, epochs=5):
    m = SinanCNN(src.Z.shape[2], H)
    def loss(model, x, b, ex):
        return nn.functional.mse_loss(model(x), src.future(tr[0][b], tr[1][b], j_rt, H))
    _fit(m, loss, src, tr[0], tr[1], None, epochs)
    with torch.no_grad():
        return [_score(m.latent, src, *s) for s in sets]
