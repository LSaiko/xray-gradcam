# Architecture overview — xray-gradcam

## Purpose
Produce Grad-CAM / Grad-CAM++ heatmaps showing which regions of a chest X-ray drove a DenseNet121 Normal-vs-Pneumonia prediction. Research/education; not a medical device.

## Data flow
```
X-ray (JPEG/PNG) -> preprocess_xray (224x224, ToTensor, ImageNet normalise)
  -> DenseNet121 forward (forward hook saves feature maps, 1xCx7x7)
  -> target class score (argmax or --class-idx) -> backward (hook saves gradients)
  -> alpha_k = mean(gradients over H,W); CAM = ReLU(sum_k alpha_k * A_k); min-max to [0,1]
  -> overlay_heatmap (resize, COLORMAP_JET, addWeighted)
  -> save_visualization: 3 panels [original | heatmap | overlay + prediction]
```

## Components
| Path | Role |
|---|---|
| `src/model.py` | `load_model` (DenseNet121, `weights=None`, loads supplied checkpoint), `get_target_layer()`, `predict()` |
| `src/gradcam.py` | `GradCAM`, `GradCAMPlusPlus`, hook lifecycle / context manager |
| `src/visualize.py` | preprocessing, overlay, figure saving, `generate_batch_report` |
| `examples/` | `run_single.py`, `run_batch.py` CLIs |
| `tests/` | Offline tests with a tiny CNN fixture; no checkpoint or images needed |

## Risks (ISO 14971-style, informal)
| Hazard | Control |
|---|---|
| Heatmap read as lesion localisation | README frames it as post-hoc explanation; low-resolution 7x7 map |
| Explaining a wrong prediction convincingly | Prediction and probability printed beside heatmap; human review |
| Checkpoint mismatch | `FileNotFoundError` on missing path; class count parameter |

## Verification (IEC 62304 language)
Pytest suite (hook cleanup, shapes/ranges, predict contract) and CI with coverage gate give software verification evidence for the toolkit. Model accuracy evidence: none in repo (**TODO**).
