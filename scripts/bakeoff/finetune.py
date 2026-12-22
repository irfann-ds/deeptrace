"""Round 2 of the bake-off: fine-tune a backbone (not just a head) to spot AI-made people.

Trains on the whole-image 512 px copies from build_set.py (held-out generator families
never used), with social-media style damage as augmentation. One training method per GPU,
side by side (Kaggle gives two T4s). Methods:
  frozen  backbone frozen, only the head learns (control: same augmentation as the others)
  lora    small low-rank add-ons (rank 16) on every attention layer (LoRA)
  effort  Effort-style: each attention weight split by SVD; the main part stays frozen,
          only the smallest singular direction learns, kept orthogonal (Effort, ICML 2025)
  last4   last 4 transformer blocks unfrozen
Head = the Round 1 winner: token means of 3 middle layers + final pooled output -> small MLP.
Writes, per method: preds_{method}.parquet (key, set, view, score) for validation (img,
damaged), the reddit dev half, and weights_{method}.pt (only the weights that learned).
"""

import glob
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

BACKBONE = "metaclip2"
METHODS = ["lora", "effort"]  # one per GPU
EPOCHS = 2
TEST = False  # True: a few hundred images, to check everything works
INPUT = "/kaggle/input"
OUT = "/kaggle/working"
TIME_LIMIT_H = 11.0
SEED = 0

BACKBONES = {  # kind, name, input size, batch size per GPU
    "metaclip2": ("hf", "facebook/metaclip-2-worldwide-l14", 224, 32),
    "pe": ("timm", "vit_pe_core_large_patch14_336.fb", 336, 16),
}
LR = {"frozen": 0.0, "lora": 1e-4, "effort": 2e-4, "last4": 1e-5}
HEAD_LR = 1e-3
FRACTIONS = (0.5, 0.67, 0.83)
HELD = {
    "google": r"^(?:imagen|nano-banana)",
    "video": r"(?:video|wan2\.1|ltxv|kling|hunyuan)",
    "bytedance": r"^seedream",
    "flux2": r"^flux\.2",
}


# ---------------------------------------------------------------- data
def held_out(model):
    return any(re.search(p, model) for p in HELD.values())


def index():
    """Every kept image: key -> (set, label, model, tar path, offset, size)."""
    meta = []
    for p in glob.glob(f"{INPUT}/**/meta_*.parquet", recursive=True):
        m = pd.read_parquet(p, columns=["key", "split", "label", "model", "kept"])
        meta.append(m[m.kept.astype(bool)])
    meta = pd.concat(meta).set_index("key")
    rows = []
    for tp in sorted(glob.glob(f"{INPUT}/**/shards/*.tar", recursive=True)):
        with tarfile.open(tp) as t:
            for m in t.getmembers():
                key, kind, _ = m.name.split(".")
                if kind == "img" and key in meta.index:
                    rows.append((key, tp, m.offset_data, m.size))
    ix = pd.DataFrame(rows, columns=["key", "tar", "off", "size"]).set_index("key")
    return ix.join(meta, how="inner")


def jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(buf).convert("RGB")


class Images(torch.utils.data.Dataset):
    """mode: train (random damage + crop), eval (resize + centre crop), damaged (fixed damage)."""

    def __init__(self, df, size, mean, std, mode):
        from torchvision.transforms import v2 as T

        self.df, self.mode, self.files = df, mode, {}
        norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
        bic = T.InterpolationMode.BICUBIC
        if mode == "train":
            self.tf = T.Compose(
                [
                    T.RandomResizedCrop(size, scale=(0.3, 1.0), interpolation=bic, antialias=True),
                    T.RandomHorizontalFlip(),
                    *norm,
                ]
            )
        else:
            self.tf = T.Compose(
                [T.Resize(size, interpolation=bic, antialias=True), T.CenterCrop(size), *norm]
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        f = self.files.get(r.tar) or self.files.setdefault(r.tar, open(r.tar, "rb"))
        f.seek(r.off)
        im = Image.open(io.BytesIO(f.read(r["size"]))).convert("RGB")
        if self.mode == "train":  # social-media style damage, each step random
            if random.random() < 0.3:
                s = random.uniform(0.4, 1.0)
                im = im.resize((max(32, round(im.width * s)), max(32, round(im.height * s))))
            if random.random() < 0.1:
                im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.5)))
            if random.random() < 0.5:
                im = jpeg(im, random.randint(40, 95))
        elif self.mode == "damaged":  # the fixed Round 1 damage
            im = im.resize((max(1, round(im.width * 0.6)), max(1, round(im.height * 0.6))))
            im = jpeg(im, 70)
        return self.tf(im), torch.tensor(float(r.label == "fake"))


# ---------------------------------------------------------------- model
class LoRALinear(nn.Module):
    """y = frozen W x + (alpha / r) * B A x, with B starting at zero (LoRA)."""

    def __init__(self, lin, r=16, alpha=32, dropout=0.1):
        super().__init__()
        self.base = lin
        self.A = nn.Parameter(torch.empty(r, lin.in_features))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.B = nn.Parameter(torch.zeros(lin.out_features, r))
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        return (
            self.base(x) + (self.drop(x) @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype) * self.scale
        )


class EffortLinear(nn.Module):
    """W = frozen main part (all but the k smallest singular directions) + learnable rest."""

    def __init__(self, lin, k=1):
        super().__init__()
        W = lin.weight.data.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = S.numel() - k
        self.register_buffer("W_main", (U[:, :r] * S[:r]) @ Vh[:r])
        self.register_buffer("s_norm", S.norm())
        self.register_buffer("s_main_sq", (S[:r] ** 2).sum())
        self.U = nn.Parameter(U[:, r:].clone())
        self.S = nn.Parameter(S[r:].clone())
        self.V = nn.Parameter(Vh[r:].clone())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.clone(), False)

    def forward(self, x):
        W = self.W_main + (self.U * self.S) @ self.V
        return F.linear(x, W.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    def reg(self):
        k = self.S.numel()
        eye = torch.eye(k, device=self.S.device)
        orth = ((self.U.T @ self.U - eye) ** 2).sum() + ((self.V @ self.V.T - eye) ** 2).sum()
        keep = ((self.s_main_sq + (self.S**2).sum()).sqrt() - self.s_norm) ** 2
        return orth + keep


class Detector(nn.Module):
    def __init__(self, bb, pretrained=True):
        super().__init__()
        self.kind, name, self.size, _ = BACKBONES[bb]
        if self.kind == "hf":
            from transformers import AutoImageProcessor, AutoModel

            m = AutoModel.from_pretrained(name)
            self.net = getattr(m, "vision_model", m)
            proc = AutoImageProcessor.from_pretrained(name)
            self.mean, self.std = proc.image_mean, proc.image_std
            self.blocks = self.net.encoder.layers
            d = self.net.config.hidden_size
        else:
            import timm

            self.net = timm.create_model(name, pretrained=pretrained, num_classes=0)
            self.mean, self.std = self.net.pretrained_cfg["mean"], self.net.pretrained_cfg["std"]
            self.blocks = self.net.blocks
            d = self.net.num_features
        n = len(self.blocks)
        self.idx = [round(n * f) for f in FRACTIONS]
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d),
            nn.Dropout(0.1),
            nn.Linear(4 * d, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
        )

    def features(self, x):
        if self.kind == "hf":
            o = self.net(pixel_values=x, output_hidden_states=True)
            mids = [o.hidden_states[i].mean(1) for i in self.idx]
            return torch.stack(mids + [o.pooler_output], 1)
        final, mids = self.net.forward_intermediates(
            x, indices=[i - 1 for i in self.idx], output_fmt="NLC", intermediates_only=False
        )
        return torch.stack([t.mean(1) for t in mids] + [self.net.forward_head(final)], 1)

    def forward(self, x):
        return self.head(self.features(x).flatten(1).float()).squeeze(1)


def attn_linears(net, kind):
    pat = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)$"
    if kind == "timm":
        pat = r".*blocks\.\d+\.attn\.(qkv|proj)$"
    return [n for n, m in net.named_modules() if isinstance(m, nn.Linear) and re.match(pat, n)]


def prepare(model, method):
    """Freeze the backbone, then open up only what the method trains."""
    for p in model.net.parameters():
        p.requires_grad = False
    names = attn_linears(model.net, model.kind)
    assert names, "no attention layers found"
    if method in ("lora", "effort"):
        wrap = LoRALinear if method == "lora" else EffortLinear
        for n in names:
            parent, child = n.rsplit(".", 1)
            mod = model.net.get_submodule(parent)
            setattr(mod, child, wrap(getattr(mod, child)))
    elif method == "last4":
        for b in model.blocks[-4:]:
            for p in b.parameters():
                p.requires_grad = True
        for n, p in model.net.named_parameters():
            if re.match(r"(post_layernorm|norm|fc_norm|attn_pool|head)\b", n):
                p.requires_grad = True
    return sum(p.numel() for p in model.net.parameters() if p.requires_grad)


# ---------------------------------------------------------------- train + predict
def predict(model, df, mode, dev, bs):
    dl = torch.utils.data.DataLoader(
        Images(df, model.size, model.mean, model.std, mode), batch_size=bs * 2, num_workers=2
    )
    out = []
    model.eval()
    with (
        torch.inference_mode(),
        torch.autocast(dev.split(":")[0], torch.float16, enabled=dev != "cpu"),
    ):
        for x, _ in dl:
            out.append(model(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def run(rank, ix):
    method = METHODS[rank]
    dev = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    random.seed(SEED + rank)
    torch.manual_seed(SEED)
    t0 = time.time()
    model = Detector(BACKBONE)
    n_train = prepare(model, method)
    model.to(dev)
    bs = BACKBONES[BACKBONE][3]
    tr = ix[(ix.split == "train") & ~ix.model.map(held_out)]
    if TEST:
        tr = tr.sample(min(len(tr), 256), random_state=SEED)
    print(f"[{method}] trainable backbone weights {n_train:,}, train images {len(tr)}", flush=True)
    dl = torch.utils.data.DataLoader(
        Images(tr, model.size, model.mean, model.std, "train"),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        persistent_workers=True,
    )
    groups = [{"params": model.head.parameters(), "lr": HEAD_LR, "weight_decay": 0.05}]
    bb_params = [p for p in model.net.parameters() if p.requires_grad]
    if bb_params:
        groups.append({"params": bb_params, "lr": LR[method], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.05
    )
    y = (tr.label == "fake").values
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((~y).sum() / y.sum(), device=dev))
    effort = [m for m in model.modules() if isinstance(m, EffortLinear)]
    scaler = torch.amp.GradScaler(enabled=dev != "cpu")
    step = 0
    for ep in range(EPOCHS):
        model.train()
        for x, t in dl:
            with torch.autocast(dev.split(":")[0], torch.float16, enabled=dev != "cpu"):
                loss = lossf(model(x.to(dev, non_blocking=True)), t.to(dev))
            if effort:
                loss = loss + 0.1 * sum(m.reg() for m in effort) / len(effort)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 100 == 0 or step == 1:
                el = time.time() - t0
                print(
                    f"[{method}] ep {ep} step {step}/{steps} loss {loss.item():.4f} "
                    f"{step * bs / el:.1f} img/s {el / 60:.0f} min",
                    flush=True,
                )
            if time.time() - t0 > TIME_LIMIT_H * 3600 * 0.75:
                print(f"[{method}] time limit: stopping training early", flush=True)
                break
    learned = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(learned, f"{OUT}/weights_{method}.pt")

    va = ix[ix.split == "validation"]
    dev_half = np.array([int(k[8:16], 16) % 2 == 0 for k in ix.index], bool)
    rd = ix[(ix.split == "test").values & dev_half]  # reddit: dev half only, the rest stays sealed
    dmg = va[np.array([int(k[:8], 16) % 3 == 0 for k in va.index], bool)]
    if TEST:
        va, rd, dmg = (d.sample(min(len(d), 128), random_state=SEED) for d in (va, rd, dmg))
    parts = []
    for name, df, mode in [
        ("validation", va, "eval"),
        ("validation", dmg, "damaged"),
        ("test", rd, "eval"),
    ]:
        if len(df):
            s = predict(model, df, mode, dev, bs)
            parts.append(
                pd.DataFrame(
                    {
                        "key": df.index,
                        "set": name,
                        "view": "img" if mode == "eval" else "damaged",
                        "score": s,
                    }
                )
            )
    pd.concat(parts).to_parquet(f"{OUT}/preds_{method}.parquet")
    print(f"[{method}] done in {(time.time() - t0) / 60:.0f} min", flush=True)


def main():
    if BACKBONES[BACKBONE][0] == "timm":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=True)
    ix = index()
    print("images:", ix.groupby(["split", "label"]).size().to_dict(), flush=True)
    # count GPUs without starting CUDA here: the workers are forked and need it uninitialised
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    n = min(len(METHODS), smi.count("GPU "))
    assert n == len(METHODS), f"need one GPU per method, have {n}"
    torch.multiprocessing.start_processes(run, args=(ix,), nprocs=n, join=True, start_method="fork")
    json.dump(
        {"backbone": BACKBONE, "methods": METHODS, "epochs": EPOCHS},
        open(f"{OUT}/summary.json", "w"),
    )


if __name__ == "__main__":
    main()
