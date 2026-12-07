# CLAUDE.md — xray-gradcam

Grad-CAM and Grad-CAM++ explainability for a DenseNet121 chest X-ray Normal/Pneumonia classifier. This repo is an **explainability toolkit**: it loads a checkpoint you supply; it does not train a model and ships none. See `README.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No runtime Claude call.
- NEVER: claim classification performance; none is measured or recorded here. Unknown = `TODO`.
- NEVER: commit checkpoints, patient images or `outputs/`.
- Keep hook lifecycle safe (hooks removed on context-manager exit; tests cover this).

## Confidence
`predict()` returns softmax probabilities; the example CLI prints one. Portfolio three-band routing (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is not implemented. TODO if a review-routing layer is wanted.

## Commands
```
pip install -r requirements.txt
pytest tests/ -v --cov=src --cov-report=term-missing    # fully offline
python examples/run_single.py --image data/test_images/x.jpg --checkpoint checkpoints/best_model.pt [--method gradcam++] [--class-idx 1]
python examples/run_batch.py ...
```
CI: `.github/workflows/tests.yml` (pytest + coverage gate, blocking ruff lint).

## Conventions
`weights=None` when building DenseNet121 (no ImageNet download); target layer from `get_target_layer()`; heatmap min-max normalised to [0,1]. Palette for new charts: `#22d3ee`, `#f97316`, `#94a3b8`.

## Regulatory language (IEC 62304 / ISO 14971)
Research/education. README argues explainability supports FDA SaMD interpretability expectations; that is motivation, not a compliance claim.
