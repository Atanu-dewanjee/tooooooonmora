"""Feature-fusion strategies for a (text, image) feature pair (Stage 5 baseline, Stage 6 comparison).

All strategies share one interface:  fit(Xt, Xv, y) / predict(Xt, Xv) / predict_proba(Xt, Xv),
and transform(Xt, Xv) -> the fused multimodal representation used by Stage 7's classifiers.
Each modality is standardised with statistics from the TRAINING rows only.

  concat_lr   [xt ; xv] -> multinomial logistic regression (class-balanced). Stage 5 baseline.
  concat_mlp  [xt ; xv] -> MLP (1 hidden layer).                          repr = hidden layer
  gmu         Gated Multimodal Unit (Arevalo et al., 2017):
                h_t = tanh(W_t x_t), h_v = tanh(W_v x_v), z = sigmoid(W_z [x_t ; x_v]),
                h = z * h_t + (1 - z) * h_v -> linear classifier.        repr = h
  bilinear    Low-rank bilinear pooling (MLB, Kim et al., 2017):
                h = tanh(U x_t) * tanh(V x_v) (Hadamard) -> linear classifier.  repr = h
              (a full bilinear tensor d_t x d_v x K is infeasible for 768 x 1536 features
               with ~800 training memes; low-rank factorisation is the standard substitute)
  late        separate class-balanced LR per modality; class probabilities averaged equally.
              No joint representation: transform() returns the concatenated per-modality
              probabilities, and Stage 7 applies late fusion with each classifier instead.

Neural strategies: AdamW, class-weighted cross-entropy, early stopping on the weighted loss of an
inner validation split carved from the TRAINING rows (the CV evaluation fold is never used).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

FUSION_KINDS = ("concat_lr", "concat_mlp", "gmu", "bilinear", "late")


def masked_softmax(logits, present: np.ndarray) -> np.ndarray:
    """Softmax over classes seen in training only; unseen classes get probability 0
    (consistent with the sklearn-based models, which cannot predict unseen classes)."""
    import torch

    mask = torch.full((logits.shape[1],), float("-inf"))
    mask[torch.as_tensor(present, dtype=torch.long)] = 0.0
    return torch.softmax(logits + mask, -1).numpy()


def balanced_weights(y, n_classes: int) -> np.ndarray:
    """'balanced' class weights over all K classes (absent classes get weight 0)."""
    w = np.zeros(n_classes, dtype=np.float32)
    present = np.unique(y)
    w[present] = compute_class_weight("balanced", classes=present, y=y)
    return w


# ---------------------------------------------------------------- torch networks
def _nets():
    import torch
    from torch import nn

    class MLPNet(nn.Module):
        def __init__(self, dims, hidden, n_out, dropout):
            super().__init__()
            self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(sum(dims), hidden), nn.ReLU(), nn.Dropout(dropout))
            self.out = nn.Linear(hidden, n_out)

        def fused(self, *xs):
            return self.body(torch.cat(xs, dim=-1))

        def forward(self, *xs):
            return self.out(self.fused(*xs))

    class GMUNet(nn.Module):
        def __init__(self, dims, hidden, n_out, dropout):
            super().__init__()
            dt, dv = dims
            self.drop_in = nn.Dropout(0.1)
            self.ht, self.hv = nn.Linear(dt, hidden), nn.Linear(dv, hidden)
            self.z = nn.Linear(dt + dv, hidden)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, n_out)

        def gate(self, xt, xv):
            return torch.sigmoid(self.z(torch.cat([xt, xv], dim=-1)))

        def fused(self, xt, xv):
            xt, xv = self.drop_in(xt), self.drop_in(xv)
            z = self.gate(xt, xv)
            return z * torch.tanh(self.ht(xt)) + (1 - z) * torch.tanh(self.hv(xv))

        def forward(self, xt, xv):
            return self.out(self.drop(self.fused(xt, xv)))

    class BilinearNet(nn.Module):
        def __init__(self, dims, hidden, n_out, dropout):
            super().__init__()
            dt, dv = dims
            self.drop_in = nn.Dropout(0.1)
            self.u, self.v = nn.Linear(dt, hidden), nn.Linear(dv, hidden)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, n_out)

        def fused(self, xt, xv):
            return torch.tanh(self.u(self.drop_in(xt))) * torch.tanh(self.v(self.drop_in(xv)))

        def forward(self, xt, xv):
            return self.out(self.drop(self.fused(xt, xv)))

    return {"mlp": MLPNet, "gmu": GMUNet, "bilinear": BilinearNet}


def train_torch_net(arch: str, Xs: list[np.ndarray], y: np.ndarray, n_classes: int, seed: int, hidden: int = 256,
                    dropout: float = 0.3, lr: float = 1e-3, weight_decay: float = 1e-2, max_epochs: int = 200,
                    patience: int = 20, batch_size: int = 64, val_frac: float = 0.15):
    """Train a fusion network; returns (net in eval mode, info dict). Xs are already standardised."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    counts = np.bincount(y, minlength=n_classes)
    strat = y if (counts[counts > 0] >= 2).all() else None
    tr, va = train_test_split(idx, test_size=val_frac, random_state=seed, stratify=strat)
    w = torch.tensor(balanced_weights(y[tr], n_classes))
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    T = [torch.tensor(X, dtype=torch.float32) for X in Xs]
    Y = torch.tensor(y, dtype=torch.long)
    net = _nets()[arch]([X.shape[1] for X in Xs], hidden, n_classes, dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        perm = rng.permutation(tr)
        for b in range(0, len(perm), batch_size):
            bi = torch.tensor(perm[b:b + batch_size])
            opt.zero_grad()
            loss = loss_fn(net(*[t[bi] for t in T]), Y[bi])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vi = torch.tensor(va)
            vloss = loss_fn(net(*[t[vi] for t in T]), Y[vi]).item()
        if vloss < best - 1e-4:
            best, best_epoch, bad = vloss, epoch, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_epoch": best_epoch, "best_val_loss": best, "epochs_run": epoch + 1}


# ---------------------------------------------------------------- unified fusion model
class FusionModel:
    def __init__(self, kind: str, n_classes: int, seed: int = 42, C: float = 0.1, hidden: int = 256,
                 dropout: float = 0.3, **train_kw):
        if kind not in FUSION_KINDS:
            raise ValueError(f"unknown fusion kind {kind}")
        self.kind, self.n_classes, self.seed, self.C = kind, n_classes, seed, C
        self.hidden, self.dropout, self.train_kw = hidden, dropout, train_kw
        self.info: dict = {}

    def _lr(self):
        return LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000, random_state=self.seed)

    def fit(self, Xt, Xv, y):
        self.present = np.unique(y)
        self.st, self.sv = StandardScaler().fit(Xt), StandardScaler().fit(Xv)
        xt, xv = self.st.transform(Xt), self.sv.transform(Xv)
        if self.kind == "concat_lr":
            self.model = self._lr().fit(np.hstack([xt, xv]), y)
        elif self.kind == "late":
            self.mt, self.mv = self._lr().fit(xt, y), self._lr().fit(xv, y)
        else:
            arch = "mlp" if self.kind == "concat_mlp" else self.kind
            Xs = [np.hstack([xt, xv])] if arch == "mlp" else [xt, xv]
            self.net, self.info = train_torch_net(arch, Xs, np.asarray(y), self.n_classes, self.seed,
                                                  hidden=self.hidden, dropout=self.dropout, **self.train_kw)
        return self

    def _inputs(self, Xt, Xv):
        xt, xv = self.st.transform(Xt), self.sv.transform(Xv)
        if self.kind in ("concat_lr", "concat_mlp"):
            return [np.hstack([xt, xv])]
        return [xt, xv]

    @staticmethod
    def _full_proba(model, X, n_classes):
        """LR probabilities mapped onto all K classes (a class absent from training gets 0)."""
        p = model.predict_proba(X)
        out = np.zeros((len(X), n_classes))
        out[:, model.classes_] = p
        return out

    def predict_proba(self, Xt, Xv) -> np.ndarray:
        if self.kind == "concat_lr":
            return self._full_proba(self.model, self._inputs(Xt, Xv)[0], self.n_classes)
        if self.kind == "late":
            xt, xv = self._inputs(Xt, Xv)
            return 0.5 * self._full_proba(self.mt, xt, self.n_classes) + 0.5 * self._full_proba(self.mv, xv, self.n_classes)
        import torch

        with torch.no_grad():
            logits = self.net(*[torch.tensor(x, dtype=torch.float32) for x in self._inputs(Xt, Xv)])
            return masked_softmax(logits, self.present)

    def predict(self, Xt, Xv) -> np.ndarray:
        return self.predict_proba(Xt, Xv).argmax(1)

    def transform(self, Xt, Xv) -> np.ndarray:
        """Fused multimodal representation (see module docstring)."""
        if self.kind == "concat_lr":
            return self._inputs(Xt, Xv)[0]
        if self.kind == "late":
            xt, xv = self._inputs(Xt, Xv)
            return np.hstack([self._full_proba(self.mt, xt, self.n_classes), self._full_proba(self.mv, xv, self.n_classes)])
        import torch

        with torch.no_grad():
            return self.net.fused(*[torch.tensor(x, dtype=torch.float32) for x in self._inputs(Xt, Xv)]).numpy()

    def gate_values(self, Xt, Xv) -> np.ndarray | None:
        """GMU only: mean gate z per sample (z > 0.5 -> leaning on text). For analysis."""
        if self.kind != "gmu":
            return None
        import torch

        xt, xv = self._inputs(Xt, Xv)
        with torch.no_grad():
            return self.net.gate(torch.tensor(xt, dtype=torch.float32), torch.tensor(xv, dtype=torch.float32)).mean(1).numpy()


class NotDifferentiable(Exception):
    """Raised when a component has no gradient path (RF, XGBoost, calibrated SVM)."""


def torch_scale(x, scaler):
    """Differentiable StandardScaler.transform."""
    import torch

    return (x - torch.as_tensor(scaler.mean_, dtype=x.dtype)) / torch.as_tensor(scaler.scale_, dtype=x.dtype)


def masked_softmax_t(logits, present: np.ndarray):
    """Differentiable version of masked_softmax (returns a tensor)."""
    import torch

    mask = torch.full((logits.shape[1],), float("-inf"), dtype=logits.dtype)
    mask[torch.as_tensor(present, dtype=torch.long)] = 0.0
    return torch.softmax(logits + mask, -1)


class Representation:
    """The multimodal representation a Stage 7 classifier sees (fit on training rows only).

      late                 -> [scaled x_t, scaled x_v]  (modalities kept separate)
      concat_lr/concat_mlp -> [scaled [x_t ; x_v]]
      gmu/bilinear         -> [h] from a fusion network trained on the training rows
    """

    def __init__(self, fusion_kind: str, fusion_hp: dict | None = None, n_classes: int | None = None,
                 seed: int = 42, neural_kw: dict | None = None):
        self.kind, self.hp, self.K, self.seed = fusion_kind, fusion_hp or {}, n_classes, seed
        self.neural_kw = neural_kw or {}

    def fit(self, Xt, Xv, y):
        if self.kind == "late":
            self.st, self.sv = StandardScaler().fit(Xt), StandardScaler().fit(Xv)
        elif self.kind in ("concat_lr", "concat_mlp"):
            self.sc = StandardScaler().fit(np.hstack([Xt, Xv]))
        else:
            self.fm = FusionModel(self.kind, n_classes=self.K, seed=self.seed,
                                  **{**self.neural_kw, **self.hp}).fit(Xt, Xv, y)
        return self

    def transform(self, Xt, Xv) -> list[np.ndarray]:
        if self.kind == "late":
            return [self.st.transform(Xt), self.sv.transform(Xv)]
        if self.kind in ("concat_lr", "concat_mlp"):
            return [self.sc.transform(np.hstack([Xt, Xv]))]
        return [self.fm.transform(Xt, Xv)]

    def torch_transform(self, ft, fv) -> list:
        import torch

        if self.kind == "late":
            return [torch_scale(ft, self.st), torch_scale(fv, self.sv)]
        if self.kind in ("concat_lr", "concat_mlp"):
            return [torch_scale(torch.cat([ft, fv], dim=-1), self.sc)]
        return [self.fm.net.fused(torch_scale(ft, self.fm.st), torch_scale(fv, self.fm.sv))]


def fusion_factory(kind: str, **fixed):
    """Candidate factory for cvrun: factory(n_classes=, seed=, **hp)."""
    def make(n_classes, seed, **hp):
        return FusionModel(kind, n_classes=n_classes, seed=seed, **{**fixed, **hp})
    return make
