"""Score fine-tuned models (Round 2) with the same measures as Round 1.

usage: python score_preds.py <run dir> <name>=<preds parquet> [...]
The run dir holds the meta parquets (out_train/, out_validation/, out_reddit/).
"""

import sys

import numpy as np
import pandas as pd
from heads import HELD, meta, tpr_at
from sklearn.metrics import roc_auc_score


def score(M, p):
    p = p.join(M[["y", "family"]], on="key")
    va = p[(p.set == "validation") & (p.view == "img")]
    dm = p[(p.set == "validation") & (p.view == "damaged")]
    rd = p[p.set == "test"]
    y, s, fam = va.y.values, va.score.values, va.family.values
    unseen = (y == 0) | (fam != "")
    seen = (y == 0) | ((fam == "") & (y == 1))
    r = {
        "seen": roc_auc_score(y[seen], s[seen]),
        "unseen": roc_auc_score(y[unseen], s[unseen]),
        "damaged": roc_auc_score(dm.y, dm.score),
        "tpr1": tpr_at(y, s),
        "reddit": roc_auc_score(rd.y, rd.score),
        "reddit_tpr1": tpr_at(rd.y.values, rd.score.values),
    }
    for f in HELD:
        m = (y == 0) | (fam == f)
        r[f"unseen_{f}"] = roc_auc_score(y[m], s[m])
    r["score"] = float(np.mean([r[k] for k in ["unseen", "damaged", "tpr1", "reddit"]]))
    return r


if __name__ == "__main__":
    M = meta(sys.argv[1])
    rows = []
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        rows.append({"model": name, **score(M, pd.read_parquet(path))})
    cols = ["model", "seen", "unseen", "damaged", "tpr1", "reddit", "reddit_tpr1", "score"]
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    print(df[cols + [f"unseen_{f}" for f in HELD]].round(3).to_string(index=False))
