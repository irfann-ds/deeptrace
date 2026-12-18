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
- [ ] Phase 1: face detection and alignment pipeline (images and video)
- [ ] Phase 2: datasets, proper splits, self-blended training data
- [ ] Phase 3: baseline detector and cross-dataset evaluation
- [ ] Phase 4: foundation-model detectors (CLIP / DINOv2) and comparison
- [ ] Phase 5: robustness, calibration and explainability
- [ ] Phase 6: API and Docker
- [ ] Phase 7: public demo, model card, CI

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create the environment and install dependencies
uv run pytest    # run the tests
uv run ruff check .
```

## License

MIT
