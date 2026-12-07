"""Stage 8c: explanations of the ACTUAL final model's predictions.

Text  - Integrated Gradients (Sundararajan et al., 2017) w.r.t. the text encoder's word embeddings,
        through encoder -> pooling -> final fusion/classifier, with the meme's image features fixed.
        Baseline: same sequence with every non-special token replaced by the pad embedding.
        Completeness check reported: delta = sum(attr) - (f(x) - f(baseline)).
Image - Grad-CAM (Selvaraju et al., 2017) or Grad-CAM++ on the image encoder's patch activations,
        through the final fusion/classifier, with the meme's text features fixed.
If the final classifier has no gradient path (SVM / RF / XGBoost), a model-agnostic occlusion
fallback is used instead (word deletion; 7x7 patch occlusion) and labelled as such in all outputs.

Quantitative summary per example: top words, IG delta, and the share of image attribution mass that
falls inside OCR text boxes vs. the boxes' share of image area ("text-region reliance").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .image_prep import pad_to_square


# ------------------------------------------------------------------ text
def integrated_gradients_text(text_enc, task_model, text: str, fv0: np.ndarray, target: int, steps: int = 32,
                              chunk: int = 8) -> dict:
    import torch

    prepared, enc = text_enc.tokenize([text])
    ids, mask = enc["input_ids"], enc["attention_mask"]
    special = enc["special_tokens_mask"][0].bool()
    emb = text_enc.word_embeddings(ids).detach()
    pad_id = text_enc.tokenizer.pad_token_id if text_enc.tokenizer.pad_token_id is not None else 0
    base = emb.clone()
    base[0, ~special] = text_enc.word_embeddings(torch.tensor([[pad_id]]))[0, 0].detach()
    fv = torch.tensor(fv0[None], dtype=torch.float32)

    def f(E):
        feats = text_enc.features_from_embeds(E, mask.repeat(E.shape[0], 1))
        return task_model.torch_proba(feats, fv.repeat(E.shape[0], 1))[:, target]

    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps  # midpoint Riemann sum
    grads = torch.zeros_like(emb)
    for b in range(0, steps, chunk):
        a = alphas[b:b + chunk].view(-1, 1, 1)
        E = (base + a * (emb - base)).requires_grad_(True)
        out = f(E).sum()
        (g,) = torch.autograd.grad(out, E)
        grads += g.sum(0, keepdim=True)
    attr = ((emb - base) * grads / steps).sum(-1)[0]
    with torch.no_grad():
        fx, fb = f(emb).item(), f(base).item()
    tok_attr = attr.detach().numpy()
    words = aggregate_words(prepared[0], enc["offset_mapping"][0].tolist(), special.tolist(), tok_attr)
    return {"method": "integrated_gradients", "words": words, "p_target": fx, "p_baseline": fb,
            "ig_delta": float(tok_attr.sum() - (fx - fb))}


def aggregate_words(prepared: str, offsets, special, tok_attr) -> list[tuple[str, float]]:
    """Sum sub-token attributions into whitespace words of the prepared string."""
    spans, start = [], None
    for i, ch in enumerate(prepared + " "):
        if ch.isspace():
            if start is not None:
                spans.append((start, i))
                start = None
        elif start is None:
            start = i
    acc = [0.0] * len(spans)
    for (s, e), sp, a in zip(offsets, special, tok_attr):
        if sp or e <= s:
            continue
        for k, (ws, we) in enumerate(spans):
            if ws <= s < we:
                acc[k] += float(a)
                break
    return [(prepared[ws:we], acc[k]) for k, (ws, we) in enumerate(spans)]


def occlusion_text(text_enc, task_model, text: str, fv0: np.ndarray, target: int) -> dict:
    words = text.split()
    variants = [text] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    Xt = np.concatenate([text_enc.encode(variants[b:b + 16]) for b in range(0, len(variants), 16)])
    p = task_model.predict_proba(Xt, np.repeat(fv0[None], len(variants), 0))[:, target]
    return {"method": "occlusion_word_deletion", "words": [(w, float(p[0] - p[i + 1])) for i, w in enumerate(words)],
            "p_target": float(p[0]), "p_baseline": None, "ig_delta": None}


# ------------------------------------------------------------------ image
def grad_cam(img_enc, task_model, img: Image.Image, ft0: np.ndarray, target: int, plus: bool = False) -> np.ndarray:
    """CAM over the padded-square input, shape (g, g), values in [0, 1]."""
    import torch

    x = img_enc.preprocess([img]).requires_grad_(True)
    with torch.enable_grad():
        feats, src, to_grid = img_enc.forward_with_activations(x)
        src.retain_grad()
        p = task_model.torch_proba(torch.tensor(ft0[None], dtype=torch.float32), feats)[0, target]
        p.backward()
    if src.grad is None:
        raise RuntimeError("Grad-CAM: activation tensor received no gradient (not on the path to the features)")
    A, G = to_grid(src.detach())[0], to_grid(src.grad.detach())[0]  # (C, g, g)
    if plus:
        g2, g3 = G ** 2, G ** 3
        denom = 2 * g2 + (A.sum((1, 2), keepdim=True) * g3)
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        w = (alpha * torch.relu(G)).sum((1, 2))
    else:
        w = G.mean((1, 2))
    cam = torch.relu((w[:, None, None] * A).sum(0)).numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def occlusion_image(img_enc, task_model, img: Image.Image, ft0: np.ndarray, target: int, grid: int = 7) -> np.ndarray:
    sq = pad_to_square(img)
    S = sq.size[0]
    cell = S / grid
    variants = [sq]
    for r in range(grid):
        for c in range(grid):
            o = sq.copy()
            ImageDraw.Draw(o).rectangle([c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=(128, 128, 128))
            variants.append(o)
    Xv = np.concatenate([img_enc.encode(variants[b:b + 8]) for b in range(0, len(variants), 8)])
    p = task_model.predict_proba(np.repeat(ft0[None], len(variants), 0), Xv)[:, target]
    drop = np.clip(p[0] - p[1:], 0, None).reshape(grid, grid)
    return drop / drop.max() if drop.max() > 0 else drop


def cam_to_original(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Upsample a square CAM to the padded square, remove the padding, return (H, W) map in [0, 1]."""
    W, H = size
    S = max(W, H)
    up = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR),
                    dtype=np.float32) / 255
    x0, y0 = (S - W) // 2, (S - H) // 2
    return up[y0:y0 + H, x0:x0 + W]


def text_region_mass(cam_orig: np.ndarray, boxes) -> tuple[float, float]:
    """(share of attribution mass inside OCR text boxes, share of image area covered by those boxes)."""
    if not boxes or cam_orig.sum() <= 0:
        return float("nan"), 0.0
    m = np.zeros_like(cam_orig, dtype=bool)
    H, W = cam_orig.shape
    for b in boxes:
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        m[max(0, int(min(ys))):min(H, int(np.ceil(max(ys)))), max(0, int(min(xs))):min(W, int(np.ceil(max(xs))))] = True
    return float(cam_orig[m].sum() / cam_orig.sum()), float(m.mean())


# ------------------------------------------------------------------ selection + rendering
def select_examples(pred_df: pd.DataFrame, n_correct: int = 2, n_incorrect: int = 2) -> pd.DataFrame:
    """Per task: most confident correct and most confident incorrect test predictions."""
    out = []
    for task, g in pred_df.groupby("task", sort=False):
        out.append(g[g["correct"]].sort_values("confidence", ascending=False).head(n_correct))
        out.append(g[~g["correct"]].sort_values("confidence", ascending=False).head(n_incorrect))
    return pd.concat(out, ignore_index=True)


def render_explanation(img: Image.Image, cams: list[tuple[str, np.ndarray]], words: list[tuple[str, float]],
                       title: str, out_path, method_note: str, top_k: int = 12):
    """One image panel per (label, CAM in original image coordinates) - e.g. Grad-CAM and Grad-CAM++ - then a
    panel of the top-k word attributions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .reporting import TEXT, TEXT2, _save

    plt.rcParams["font.family"] = ["Nirmala UI", "DejaVu Sans"]  # Nirmala UI ships Bengali glyphs on Windows
    n = len(cams)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.2 * n + 4.8, 4.6), gridspec_kw={"width_ratios": [1.1] * n + [1]})
    for ax, (label, cam_orig) in zip(axes[:n], cams):
        ax.imshow(img)
        ax.imshow(cam_orig, cmap="inferno", alpha=0.45, extent=(0, img.size[0], img.size[1], 0))
        ax.axis("off")
        ax.set_title(f"image attribution: {label}", fontsize=9, color=TEXT2, loc="left")
    a2 = axes[n]
    ws = sorted([w for w in words if w[0].strip()], key=lambda w: abs(w[1]), reverse=True)[:top_k][::-1]
    if ws:
        vals = [w[1] for w in ws]
        a2.barh(range(len(ws)), vals, color=["#257de0" if v >= 0 else "#f47230" for v in vals], height=0.6)
        a2.set_yticks(range(len(ws)), [w[0] for w in ws], fontsize=9)
        a2.axvline(0, color=TEXT2, lw=0.8)
        a2.set_xlabel("attribution to predicted class (blue supports, orange opposes)", fontsize=7.5, color=TEXT2)
        for s in ("top", "right"):
            a2.spines[s].set_visible(False)
    else:
        a2.text(0.5, 0.5, "no OCR text for this meme", ha="center", va="center", color=TEXT2)
        a2.axis("off")
    a2.set_title("text attribution (top words)", fontsize=9, color=TEXT2, loc="left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.text(0.01, -0.02, method_note, fontsize=7, color=TEXT2)
    fig.tight_layout()
    _save(fig, out_path)
