"""Round 1 of the bake-off: turn every image into features with one frozen backbone.

Reads the tar shards made by build_set.py (attached as kernel sources) and writes,
for each set (train / validation / test=reddit) and view (img / face / damaged):
  {backbone}/{set}_{view}.npy   float16 [N, 4, D]: token means of 3 middle layers
                                + the final pooled output
  {backbone}/{set}_{view}.keys  one image key per line, same order
"damaged" = the 512 image shrunk to 60% and re-saved as JPEG q70 (a social-media stand-in),
made for every third validation image only (damaged_face: the same for its face crop).
"""

import glob
import io
import json
import os
import subprocess
import sys
import tarfile
import time

import numpy as np
import torch
from PIL import Image

RUN = ["clip"]  # backbones to run, one after another
TEST = False  # True: only 256 images per set/view, to check the pipeline
OUT = "/kaggle/working"
BATCH = 64

BACKBONES = {  # kind, name, input size
    "clip": ("hf", "openai/clip-vit-large-patch14", 224),
    "siglip2": ("hf", "google/siglip2-so400m-patch14-224", 224),
    "dinov2": ("hf", "facebook/dinov2-large", 224),
    "metaclip2": ("hf", "facebook/metaclip-2-worldwide-l14", 224),
    "dinov3": ("hf", "facebook/dinov3-vitl16-pretrain-lvd1689m", 224),
    "pe": ("timm", "vit_pe_core_large_patch14_336.fb", 336),
}
FRACTIONS = (0.5, 0.67, 0.83)  # which middle layers to keep, as a fraction of depth


def list_items():
    """(set, view, key, tar path, byte offset, size) for every image we want."""
    items = []
    for tp in sorted(glob.glob("/kaggle/input/**/shards/*.tar", recursive=True)):
        split = os.path.basename(tp).split("-")[0]
        with tarfile.open(tp) as t:
            for m in t.getmembers():
                key, kind, _ = m.name.split(".")
                if kind == "img":
                    items.append((split, "img", key, tp, m.offset_data, m.size))
                    if split == "validation" and int(key[:8], 16) % 3 == 0:
                        items.append((split, "damaged", key, tp, m.offset_data, m.size))
                elif kind == "face":
                    items.append((split, "face", key, tp, m.offset_data, m.size))
                    if split == "validation" and int(key[:8], 16) % 3 == 0:
                        items.append((split, "damaged_face", key, tp, m.offset_data, m.size))
    if TEST:
        seen, keep = {}, []
        for it in items:
            n = seen.get(it[:2], 0)
            if n < 256:
                keep.append(it)
                seen[it[:2]] = n + 1
        items = keep
    return items


class Images(torch.utils.data.Dataset):
    def __init__(self, items, size, mean, std):
        from torchvision.transforms import v2 as T

        self.items, self.files = items, {}
        self.tf = T.Compose(
            [
                T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.CenterCrop(size),
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(mean, std),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, view, _, tp, off, size = self.items[i]
        f = self.files.get(tp) or self.files.setdefault(tp, open(tp, "rb"))
        f.seek(off)
        im = Image.open(io.BytesIO(f.read(size))).convert("RGB")
        if view.startswith("damaged"):
            im = im.resize(
                (max(1, round(im.width * 0.6)), max(1, round(im.height * 0.6))), Image.BICUBIC
            )
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=70)
            im = Image.open(buf).convert("RGB")
        return self.tf(im)


def load(bb, device):
    kind, name, size = BACKBONES[bb]
    if kind == "hf":
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(name)
        m = AutoModel.from_pretrained(name, torch_dtype=torch.float16)
        m = getattr(m, "vision_model", m).to(device).eval()

        def run(x):
            o = m(pixel_values=x, output_hidden_states=True)
            hs = o.hidden_states
            L = len(hs) - 1
            mids = [hs[round(L * f)].float().mean(1) for f in FRACTIONS]
            return torch.stack(mids + [o.pooler_output.float()], 1)

        return run, size, proc.image_mean, proc.image_std
    import timm

    m = timm.create_model(name, pretrained=True, num_classes=0).half().to(device).eval()
    L = len(m.blocks)
    idx = [round(L * f) - 1 for f in FRACTIONS]

    def run(x):
        final, mids = m.forward_intermediates(
            x, indices=idx, output_fmt="NLC", intermediates_only=False
        )
        pooled = m.forward_head(final)
        return torch.stack([t.float().mean(1) for t in mids] + [pooled.float()], 1)

    cfg = m.pretrained_cfg
    return run, size, cfg["mean"], cfg["std"]


def worker(rank, bb, world, items, tmp):
    device = f"cuda:{rank}"
    run, size, mean, std = load(bb, device)
    part = items[rank::world]
    dl = torch.utils.data.DataLoader(
        Images(part, size, mean, std),
        batch_size=BATCH,
        num_workers=max(1, 4 // world),
        pin_memory=True,
    )
    out, t0 = [], time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b, x in enumerate(dl):
            out.append(run(x.to(device, non_blocking=True).half()).cpu().numpy().astype(np.float16))
            if b % 200 == 0:
                print(
                    f"gpu{rank}: {b * BATCH}/{len(part)} images, "
                    f"{b * BATCH / (time.time() - t0 + 1e-9):.0f} img/s",
                    flush=True,
                )
    np.save(f"{tmp}/part{rank}.npy", np.concatenate(out))


def main():
    items = list_items()
    # count GPUs without starting CUDA here: the workers are forked and need it uninitialised
    world = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count(
        "GPU "
    )
    print("gpus:", world, flush=True)
    for bb in RUN:
        extract(bb, items, world)


def extract(bb, items, world):
    if BACKBONES[bb][0] == "timm":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=True)
    t0 = time.time()
    counts = {}
    for it in items:
        counts[f"{it[0]}_{it[1]}"] = counts.get(f"{it[0]}_{it[1]}", 0) + 1
    print(bb, "items:", counts, flush=True)
    tmp = f"/kaggle/temp/parts_{bb}"
    out = f"{OUT}/{bb}"
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    torch.multiprocessing.start_processes(
        worker, args=(bb, world, items, tmp), nprocs=world, join=True, start_method="fork"
    )
    parts = [np.load(f"{tmp}/part{r}.npy") for r in range(world)]
    feats = np.empty((len(items),) + parts[0].shape[1:], np.float16)
    for r in range(world):
        feats[r::world] = parts[r]
    assert np.isfinite(feats.astype(np.float32)).all(), "non-finite features"
    for name in counts:
        sel = [i for i, it in enumerate(items) if f"{it[0]}_{it[1]}" == name]
        np.save(f"{out}/{name}.npy", feats[sel])
        open(f"{out}/{name}.keys", "w").write("\n".join(items[i][2] for i in sel))
    summary = {
        "backbone": bb,
        "model": BACKBONES[bb][1],
        "counts": counts,
        "shape": list(feats.shape[1:]),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
