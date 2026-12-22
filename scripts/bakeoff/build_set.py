"""Build the bake-off set: pictures of people from OpenFake, real and AI-made.

Streams random chunks (row groups) of OpenFake from Hugging Face, keeps images that
show a person (a face found by YuNet, or a body found by Faster R-CNN), and saves:
  - the whole image, shrunk so its longer side is 512 px (JPEG quality 95)
  - a 512 x 512 crop from the centre at the original resolution (pixels never resized)
  - the largest face, cropped square and resized to 224 px (when there is one)
  - one metadata row per image looked at (kept or not), in meta.parquet
Everything is re-saved as JPEG on purpose: OpenFake's real photos are JPEGs and many
fakes are PNGs, so keeping the original format would let a model cheat on file type.
Images smaller than 256 px are skipped: only real photos are that small (thumbnails).

Runs as a Kaggle GPU script. Settings used for the three runs:
  train pool  SPLIT="train", FAKE_CAP_PER_MODEL=800, TARGET 30,000 real + 30,000 fake
  validation  SPLIT="validation", no cap, no target (whole split)
  reddit      SPLIT="test", file glob core/ -> reddit/, no cap, no target
"""

import hashlib
import io
import json
import os
import random
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torchvision
from huggingface_hub import HfFileSystem
from PIL import Image

# ---- settings (the builder is pushed twice: once for "train", once for "validation") ----
SPLIT = "train"
TEST = False  # True: only a few chunks, to check everything works
FAKE_CAP_PER_MODEL = 800  # at most this many kept people images per generator
TARGET = {"real": 30000, "fake": 30000}
TIME_LIMIT_H = 10.0  # Kaggle stops sessions at 12 h
OUT = "/kaggle/working"
SEED = 0
# --------------------------------------------------------------------------------------

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/"
    "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)
YUNET_SHA = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
YUNET_PATH = "/kaggle/temp/yunet.onnx"
FACE_SCORE, MIN_FACE_PX = 0.8, 32
PERSON_SCORE, MIN_PERSON_AREA = 0.8, 0.03
MIN_SIDE = 256
COLUMNS = [
    "id",
    "split",
    "label",
    "model",
    "type",
    "prompt",
    "file",
    "row_group",
    "row",
    "n_persons",
    "person_area",
    "kept",
    "has_face_crop",
    "has_native_crop",
    "fmt",
    "w",
    "h",
    "n_faces",
    "face_box",
    "face_score",
    "error",
    "key",
    "shard",
]


def fetch_yunet():
    os.makedirs(os.path.dirname(YUNET_PATH), exist_ok=True)
    urllib.request.urlretrieve(YUNET_URL, YUNET_PATH)
    assert hashlib.sha256(open(YUNET_PATH, "rb").read()).hexdigest() == YUNET_SHA, (
        "YuNet checksum mismatch"
    )


_yunet = None


def prepare(item):
    """Worker: decode, find faces, make the 512 px image and the face crop (process pool)."""
    global _yunet
    key, raw = item
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = im.format
        im = im.convert("RGB")
    except Exception as e:
        return key, {"error": str(e)[:100]}, None, None
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return key, {"fmt": fmt, "w": w, "h": h, "error": "too small"}, None, None
    rgb = np.asarray(im)
    # Faces: run YuNet on a copy at most 1024 px wide, scale boxes back.
    s = min(1.0, 1024 / max(w, h))
    small = (
        cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        if s < 1
        else rgb
    )
    if _yunet is None:
        _yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (0, 0), FACE_SCORE)
    _yunet.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _yunet.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    faces = [] if faces is None else [f for f in faces if min(f[2], f[3]) / s >= MIN_FACE_PX]
    info = {"fmt": fmt, "w": w, "h": h, "n_faces": len(faces), "face_box": None, "face_score": 0.0}
    face_jpg = None
    if faces:
        f = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = (float(v) / s for v in f[:4])
        side = 1.3 * max(fw, fh)
        cx, cy = x + fw / 2, y + fh / 2
        box = (
            round(cx - side / 2),
            round(cy - side / 2),
            round(cx + side / 2),
            round(cy + side / 2),
        )
        info.update(face_box=list(box), face_score=float(f[14]))
        crop = im.crop(box).resize(
            (224, 224), Image.LANCZOS
        )  # pads with black if box leaves the image
        b = io.BytesIO()
        crop.save(b, "JPEG", quality=95)
        face_jpg = b.getvalue()
    s5 = min(1.0, 512 / max(w, h))
    im512 = im.resize((round(w * s5), round(h * s5)), Image.LANCZOS) if s5 < 1 else im
    b = io.BytesIO()
    im512.save(b, "JPEG", quality=95)
    native = None
    if min(w, h) >= 512:
        x0, y0 = (w - 512) // 2, (h - 512) // 2
        c = io.BytesIO()
        im.crop((x0, y0, x0 + 512, y0 + 512)).save(c, "JPEG", quality=95)
        native = c.getvalue()
    return key, info, (b.getvalue(), native), face_jpg


def main():
    t0 = time.time()
    random.seed(SEED)
    fetch_yunet()
    cpu_pool = Pool(4)  # start workers before CUDA is initialised
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    det = (
        torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        .to(dev)
        .eval()
    )
    to_t = torchvision.transforms.functional.to_tensor

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/ComplexDataLab/OpenFake/core/{SPLIT}-*.parquet"))

    def n_groups(f):  # only reads each file's small footer
        with fs.open(f, "rb", block_size=1 << 16) as h:
            return f, pq.ParquetFile(h).num_row_groups

    with ThreadPoolExecutor(16) as ex:
        chunks = [(f, g) for f, n in ex.map(n_groups, files) for g in range(n)]
    random.shuffle(chunks)
    if TEST:
        chunks = chunks[:6]
    print(
        f"{SPLIT}: {len(files)} files, {len(chunks)} chunks, listed in {time.time() - t0:.0f}s",
        flush=True,
    )

    def read_chunk(c):
        f, g = c
        for attempt in range(3):
            try:
                with fs.open(f, "rb", block_size=8 << 20) as h:
                    t = pq.ParquetFile(h).read_row_group(
                        g, columns=["image", "prompt", "label", "model", "type", "row_id"]
                    )
                return c, t.to_pydict()
            except Exception as e:
                print("retry", c, e, flush=True)
                time.sleep(5 * (attempt + 1))
        return c, None

    kept = {"real": 0, "fake": 0}
    per_model = {}
    meta = []
    shard = None
    shard_n = 0
    shard_i = 0
    os.makedirs(f"{OUT}/shards", exist_ok=True)

    def new_shard():
        nonlocal shard, shard_n, shard_i
        if shard:
            shard.close()
        shard = tarfile.open(f"{OUT}/shards/{SPLIT}-{shard_i:04d}.tar", "w")
        shard_n = 0
        shard_i += 1

    def add(name, data):
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        shard.addfile(ti, io.BytesIO(data))

    new_shard()

    def done():
        return all(kept[k] >= TARGET[k] for k in TARGET) or time.time() - t0 > TIME_LIMIT_H * 3600

    def prefetched(pool, ahead=8):
        # Keep at most `ahead` chunks (about 100 MB each) downloading or waiting in memory.
        futs = [pool.submit(read_chunk, c) for c in chunks[:ahead]]
        nxt = ahead
        while futs:
            c, d = futs.pop(0).result()
            if nxt < len(chunks):
                futs.append(pool.submit(read_chunk, chunks[nxt]))
                nxt += 1
            yield c, d

    with ThreadPoolExecutor(6) as io_pool:
        for n_chunk, (c, d) in enumerate(prefetched(io_pool)):
            if d is None or done():
                if done():
                    break
                continue
            want = []
            for i, (lab, mod) in enumerate(zip(d["label"], d["model"], strict=True)):
                full = kept[lab] >= TARGET[lab] or (
                    lab == "fake" and per_model.get(mod, 0) >= FAKE_CAP_PER_MODEL
                )
                if not full:
                    want.append(i)
            items = [(i, d["image"][i]["bytes"]) for i in want]
            res = cpu_pool.map(prepare, items, chunksize=4)
            # Body detector on the GPU, on the 512 px images.
            ok = [r for r in res if r[2] is not None]
            persons = {}
            for b in range(0, len(ok), 16):
                batch = ok[b : b + 16]
                ims = [to_t(Image.open(io.BytesIO(r[2][0]))).to(dev) for r in batch]
                with torch.no_grad():
                    out = det(ims)
                for r, im_t, o in zip(batch, ims, out, strict=True):
                    area = im_t.shape[1] * im_t.shape[2]
                    best = 0.0
                    n = 0
                    for box, lab_, sc in zip(o["boxes"], o["labels"], o["scores"], strict=True):
                        if lab_.item() == 1 and sc.item() >= PERSON_SCORE:
                            frac = ((box[2] - box[0]) * (box[3] - box[1])).item() / area
                            if frac >= MIN_PERSON_AREA:
                                n += 1
                                best = max(best, frac)
                    persons[r[0]] = (n, best)
            for i, info, jpgs, face_jpg in res:
                n_p, p_area = persons.get(i, (0, 0.0))
                has_person = bool(info.get("n_faces", 0) > 0 or n_p > 0)
                lab, mod = d["label"][i], d["model"][i]
                rid = d["row_id"][i] or f"{c[0].split('/')[-1]}:{c[1]}:{i}"
                row = {
                    "id": rid,
                    "split": SPLIT,
                    "label": lab,
                    "model": mod,
                    "type": d["type"][i],
                    "prompt": (d["prompt"][i] or "")[:500],
                    "file": c[0].split("/")[-1],
                    "row_group": c[1],
                    "row": i,
                    "n_persons": n_p,
                    "person_area": p_area,
                    "kept": has_person,
                    "has_face_crop": face_jpg is not None and has_person,
                    "has_native_crop": jpgs is not None and jpgs[1] is not None,
                    **{k: (json.dumps(v) if k == "face_box" else v) for k, v in info.items()},
                }
                row = {**{k: None for k in COLUMNS}, **row}
                meta.append(row)
                if not has_person or "error" in info:
                    row["kept"] = False
                    continue
                safe = hashlib.sha1(rid.encode()).hexdigest()[:16]
                row["key"] = safe
                row["shard"] = shard_i - 1
                row["kept"] = True
                add(f"{safe}.img.jpg", jpgs[0])
                if jpgs[1]:
                    add(f"{safe}.native.jpg", jpgs[1])
                if face_jpg:
                    add(f"{safe}.face.jpg", face_jpg)
                shard_n += 1
                if shard_n >= 2000:
                    new_shard()
                kept[lab] += 1
                if lab == "fake":
                    per_model[mod] = per_model.get(mod, 0) + 1
            if n_chunk % 20 == 0:
                el = time.time() - t0
                print(
                    f"chunk {n_chunk}/{len(chunks)} looked {len(meta)} kept {kept} "
                    f"models {len(per_model)} "
                    f"{len(meta) / el:.1f} img/s {el / 60:.0f} min",
                    flush=True,
                )
                pq.write_table(pa.Table.from_pylist(meta), f"{OUT}/meta_{SPLIT}.parquet")
    shard.close()
    cpu_pool.close()
    pq.write_table(pa.Table.from_pylist(meta), f"{OUT}/meta_{SPLIT}.parquet")
    summary = {
        "split": SPLIT,
        "looked": len(meta),
        "kept": kept,
        "per_model": per_model,
        "minutes": round((time.time() - t0) / 60, 1),
        "shards": shard_i,
    }
    json.dump(summary, open(f"{OUT}/summary_{SPLIT}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
