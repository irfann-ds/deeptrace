"""Round 1 of the bake-off: train small heads on frozen features and score them.

usage: python heads.py <run dir> <backbone> [<backbone> ...]
The run dir holds feats/{backbone}/{set}_{view}.npy/.keys from extract.py, the meta parquets
from build_set.py in out_train/, out_validation/, out_reddit/, and gets results/{backbone}.json.

For each backbone: views (img / face / both) x layers (last / multi) x heads (linear / mlp).
Held-out generator families are never trained on. Everything is scored on validation only:
  unseen   AUC, validation reals vs held-out family fakes
  damaged  AUC on every third validation image after shrink + JPEG q70
  tpr1     share of fakes caught when only 1% of reals are flagged
  reddit   AUC on the dev half of the OpenFake reddit set (real social-media posts), if built
score = mean of those four. seen AUC (generators trained on) is reported but not scored.
"""

import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

HELD = {
    "google": r"^(?:imagen|nano-banana)",
    "video": r"(?:video|wan2\.1|ltxv|kling|hunyuan)",
    "bytedance": r"^seedream",
    "flux2": r"^flux\.2",
}
SEED = 0


def family(model):
    for f, p in HELD.items():
        if re.search(p, model):
            return f
    return ""


def meta(run):
    parts = []
    for d, s in [("out_train", "train"), ("out_validation", "validation"), ("out_reddit", "test")]:
        p = f"{run}/{d}/meta_{s}.parquet"
        if os.path.exists(p):
            m = pd.read_parquet(p)
            parts.append(m[m.kept.astype(bool)].assign(set=s))
    m = pd.concat(parts).set_index("key")
    m["y"] = (m.label == "fake").astype(int)
    m["family"] = m.model.map(family)
    return m


def load(root, bb, split, view):
    p = f"{root}/{bb}/{split}_{view}"
    if not os.path.exists(p + ".npy"):
        return None
    X = np.load(p + ".npy").astype(np.float32)
    return pd.Series(list(X), index=open(p + ".keys").read().split("\n"))


def build(img, face, keys, view, layers):
    """Feature matrix for `keys`; face view returns (X, has_face mask)."""
    pick = (lambda a: a[-1]) if layers == "last" else (lambda a: a.reshape(-1))
    fi = np.stack([pick(img[k]) for k in keys])
    if view == "img":
        return fi, None
    has = np.array([face is not None and k in face.index for k in keys])
    d = fi.shape[1]
    ff = np.stack(
        [pick(face[k]) if h else np.zeros(d, np.float32) for k, h in zip(keys, has, strict=True)]
    )
    if view == "face":
        return ff, has
    return np.concatenate([fi, ff, has[:, None].astype(np.float32)], 1), None


def fit(X, y, kind):
    torch.manual_seed(SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    if kind == "linear":  # plain logistic regression, solved to convergence
        lr = LogisticRegression(alpha=10.0, max_iter=3000, class_weight="balanced").fit(
            (X - mu) / sd, y
        )
        return lambda Z: lr.decision_function((Z - mu) / sd)
    Xt = torch.tensor((X - mu) / sd)
    yt = torch.tensor(y, dtype=torch.float32)
    d = X.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Dropout(0.1),
        torch.nn.Linear(d, 512),
        torch.nn.GELU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(512, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pos_w = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    epochs = 20
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 1e-3, total_steps=epochs * ((len(y) + 511) // 512)
    )
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y), generator=g).split(512):
            opt.zero_grad()
            lossf(net(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
            sched.step()
    net.eval()

    def predict(Z):
        with torch.no_grad():
            return net(torch.tensor((Z - mu) / sd)).squeeze(1).numpy()

    return predict


def tpr_at(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def run(root, bb, M):
    F = {
        (s, v): load(root, bb, s, v)
        for s in ["train", "validation", "test"]
        for v in ["img", "face", "damaged", "damaged_face"]
    }
    tr = M.loc[[k for k in F["train", "img"].index]]
    tr = tr[tr.family == ""]  # never train on held-out families
    va = M.loc[list(F["validation", "img"].index)]
    dmg_keys = list(F["validation", "damaged"].index)
    rd = None
    if F["test", "img"] is not None and (M.set == "test").any():
        rd = M.loc[
            [k for k in F["test", "img"].index if int(k[8:16], 16) % 2 == 0]
        ]  # dev half only
    results = []
    for layers in ["last", "multi"]:
        for kind in ["linear", "mlp"]:
            preds = {}
            for view in ["img", "face", "both"]:
                X, has = build(F["train", "img"], F["train", "face"], list(tr.index), view, layers)
                y = tr.y.values
                if has is not None:
                    X, y = X[has], y[has]
                predict = fit(X, y, kind)

                # bind this view's head (default args), so later loop steps cannot change it
                def score(img, face, keys, view=view, predict=predict, layers=layers, preds=preds):
                    Z, h = build(img, face, keys, view, layers)
                    s = predict(Z)
                    if h is not None:  # no face found: fall back to the whole-image head
                        s[~h] = preds["img"](
                            img, None, [k for k, x in zip(keys, h, strict=True) if not x]
                        )
                    return s

                preds[view] = score
                sv = score(F["validation", "img"], F["validation", "face"], list(va.index))
                sd = score(F["validation", "damaged"], F["validation", "damaged_face"], dmg_keys)
                yv = va.y.values
                seen = (yv == 0) | (va.family.eq("") & (yv == 1))
                unseen = (yv == 0) | va.family.ne("").values
                r = {
                    "backbone": bb,
                    "view": view,
                    "layers": layers,
                    "head": kind,
                    "seen": roc_auc_score(yv[seen], sv[seen]),
                    "unseen": roc_auc_score(yv[unseen], sv[unseen]),
                    "damaged": roc_auc_score(M.loc[dmg_keys].y.values, sd),
                    "tpr1": tpr_at(yv, sv),
                }
                for f in HELD:
                    m = (yv == 0) | (va.family == f).values
                    r[f"unseen_{f}"] = roc_auc_score(yv[m], sv[m])
                if rd is not None:
                    sr = score(F["test", "img"], F["test", "face"], list(rd.index))
                    r["reddit"] = roc_auc_score(rd.y.values, sr)
                parts = [r[k] for k in ["unseen", "damaged", "tpr1", "reddit"] if k in r]
                r["score"] = float(np.mean(parts))
                results.append(r)
                print(
                    f"{bb:10s} {view:5s} {layers:5s} {kind:6s} seen {r['seen']:.3f} "
                    f"unseen {r['unseen']:.3f} damaged {r['damaged']:.3f} tpr1 {r['tpr1']:.3f} "
                    f"reddit {r.get('reddit', float('nan')):.3f} "
                    f"score {r['score']:.3f}",
                    flush=True,
                )
    return results


if __name__ == "__main__":
    rundir, bbs = sys.argv[1], sys.argv[2:]
    M = meta(rundir)
    os.makedirs(f"{rundir}/results", exist_ok=True)
    for bb in bbs:
        res = run(f"{rundir}/feats", bb, M)
        json.dump(res, open(f"{rundir}/results/{bb}.json", "w"), indent=1)
