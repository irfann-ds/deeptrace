# DeepTrace

Face deepfake detection built to work on real-world images and videos, not just the dataset it was trained on.

> **Status: early development.** Nothing here is a working detector yet. This README will report results only once they are measured.

## Goal

Most deepfake detectors score near-perfectly on their own test set and then fail on fakes made with a different method, or on videos that were compressed after being shared online. DeepTrace is built around that problem:

- **Cross-dataset evaluation:** trained on one set of deepfakes, tested on others it has never seen.
- **Robustness:** measured on compressed, resized and re-uploaded media.
- **Honest reporting:** detection rate at a fixed false-alarm rate, calibration, and documented limitations.

## Roadmap

- [x] Phase 0: project setup
- [x] Phase 1: face detection and cropping pipeline (images and video)
- [x] Phase 2: datasets, proper splits, self-blended training data
- [ ] Phase 3: baseline detector and cross-dataset evaluation
- [ ] Phase 4: foundation-model detectors (CLIP / DINOv2) and comparison
- [ ] Phase 5: robustness, calibration and explainability
- [ ] Phase 6: API and Docker
- [ ] Phase 7: public demo, model card, CI

## Face extraction

Every image or video goes through the same first step: find the face and cut out a square crop around it.

```bash
uv run deeptrace extract-faces photo.jpg interview.mp4 some_folder/ --out crops/
```

- **Detector:** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT license, ~230 KB, fast on CPU). The model is downloaded on first use to `~/.cache/deeptrace` and verified by SHA-256.
- **Crops:** square, 1.3× the face box so the face boundary (where face swaps leave blending artifacts) is included, resized to 224×224 and saved as **PNG**. JPEG would add compression artifacts on top of the ones we want to detect.
- **Videos:** 32 frames spread evenly over the clip, read in order (exact, unlike seeking).
- **Index:** `crops/faces.jsonl` records the source file, frame, timestamp, face box, landmarks and detection score for every crop.

Options: `--frames`, `--size` (0 = native resolution), `--margin`, `--max-faces`, `--min-score`. Run `uv run deeptrace extract-faces --help` for details.

**Known limitations:**

- **No head-tilt alignment yet.** YuNet's five landmarks barely follow head roll (a face rotated 20° reads as about 2°). Measured with MediaPipe, 95% of FaceForensics++ heads tilt less than 11°, so training uses small random rotations instead of straightening every face.
- **No face tracking across frames.** In videos with several people, `--max-faces 1` keeps the largest face in each frame, which may not always be the same person.
- YuNet is tuned for faces roughly 10–300 px. Large images are shrunk before detection, with a second, smaller pass for extreme close-ups.

## Data splits

[`splits.py`](src/deeptrace/splits.py) lists every video with its split and real/fake label.

| Split | Real | Fake | Source |
|---|---|---|---|
| train | 720 | 3,600 | FaceForensics++ |
| val | 140 | 700 | FaceForensics++ |
| test | 140 | 700 | FaceForensics++ |
| test (unseen dataset) | 363 | 3,068 | Google DeepFakes Detection |

FaceForensics++ uses its [official splits](https://github.com/ondyari/FaceForensics/tree/master/dataset/splits). A test checks that no source video appears in two splits, because that kind of leak makes a detector look better than it is.

## Training data

With the videos in `data/ffpp`, two commands prepare the training images:

```bash
uv sync --extra train
uv run python -m deeptrace.crop_dataset data/ffpp data/crops   # face crops, a few hours
uv run python -m deeptrace.landmark_dataset data/crops         # 478 face landmarks per crop
```

- **The right face:** some FaceForensics++ videos show two people and only one is fake. Each fake frame is compared with the original, and the face that changed most is kept. DFD fakes can't be compared this way, so there every face is kept (up to 5 per frame).
- **Self-blended images:** [`self_blend.py`](src/deeptrace/self_blend.py) pastes a slightly changed copy of a real face onto itself. A detector trained on these has to learn pasting marks instead of one deepfake tool. The idea is from [Shiohara and Yamasaki, CVPR 2022](https://arxiv.org/abs/2204.08376). The code and settings here are our own, so results will differ from the paper.
- **Fair pairs:** [`dataset.py`](src/deeptrace/dataset.py) always returns a real face and a fake of the same person, with the same random changes (compression, blur, colour). The fake is a FaceForensics++ fake or a self-blended image, and both options use the same real faces.
- **Landmarks** come from [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) (Apache 2.0). They are only needed for training.

## Baseline results

An EfficientNet-B0 trained on the FaceForensics++ fakes, scored per video. This is the starting point to beat, not a finished detector.

| Test set | AUC | Fakes caught at 1% false alarms |
|---|---|---|
| FaceForensics++ test (same deepfake tools as training) | 0.987 | 85% |
| Google DeepFakes Detection (unseen) | 0.866 | 26% |
| WildDeepfake test (unseen, internet videos) | 0.800 | 15% |

AUC is the chance that a random fake scores higher than a random real video (0.5 is guessing). The FaceForensics++ test set has only 140 real videos, so its 1% column rests on a single allowed false alarm. WildDeepfake comes as ready-made face crops, framed a bit tighter than ours.

```bash
uv run python -m deeptrace.train data/crops data/runs/ffpp --fakes ffpp   # about 4 hours on an M2 Mac
uv run python -m deeptrace.evaluate data/runs/ffpp/best.pt data/crops data/wilddeepfake_test
```

## Data use

Research datasets such as FaceForensics++, Celeb-DF and WildDeepfake are used under their own non-commercial licenses. They are never committed to this repository, and no frames or face crops from them are published here. Evaluation-only datasets are never used for training.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra train   # create the environment, including PyTorch and MediaPipe
uv run pytest           # run the tests
uv run ruff check .
```

## License

MIT
