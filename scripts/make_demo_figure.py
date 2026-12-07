"""
make_demo_figure.py -- Generate a DEMO Grad-CAM figure for the README.

What this produces
------------------
A three-panel PNG (synthetic input | Grad-CAM heatmap | overlay) created with
the repo's own pipeline code (src.model, src.visualize, src.gradcam).

It is a demonstration of the visualisation pipeline only:

* The DenseNet121 weights are RANDOM (torch default init, fixed seed). No
  pretrained or trained weights are downloaded or used.
* The input is a SYNTHETIC analytic image (gradients and ellipses). It is not
  an X-ray and contains no patient data.
* The output carries no prediction, no confidence and no diagnostic meaning.

Usage
-----
    python scripts/make_demo_figure.py
    python scripts/make_demo_figure.py --output docs/images/gradcam_demo.png

Runs on CPU only. CUDA is hidden before torch is imported.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Hide any GPU before torch is imported. Plain assignment so it always applies.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# ---------------------------------------------------------------------------
# Make the project root importable regardless of the launch directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import models  # noqa: E402

from src.gradcam import GradCAM  # noqa: E402
from src.model import get_target_layer, load_model  # noqa: E402
from src.visualize import overlay_heatmap, preprocess_xray  # noqa: E402

SEED = 0
IMAGE_SIZE = 224
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "images" / "gradcam_demo.png"


def make_synthetic_image(path, size=IMAGE_SIZE):
    """
    Write a smooth analytic grayscale phantom to ``path``.

    Uses a vertical gradient plus two soft ellipses. No randomness, so the
    input is identical on every run. This is not an X-ray.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = 0.25 + 0.35 * yy
    for cx, cy, rx, ry, amp in [(0.35, 0.45, 0.14, 0.26, 0.45),
                                (0.65, 0.45, 0.14, 0.26, 0.45),
                                (0.50, 0.70, 0.10, 0.08, 0.30)]:
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 2.0)
        img = img + amp * blob
    img = np.clip(img, 0.0, 1.0)
    Image.fromarray((img * 255).astype(np.uint8), mode="L").save(path)


def make_random_model(tmp_dir):
    """
    Build a DenseNet121 with a 2-class head, random init, and save its state.

    The state dict is loaded back through the repo's load_model() so the
    loader code path is exercised. No network download happens.
    """
    torch.manual_seed(SEED)
    net = models.densenet121(weights=None)
    net.classifier = nn.Linear(net.classifier.in_features, 2)
    ckpt_path = Path(tmp_dir) / "random_densenet121.pt"
    torch.save(net.state_dict(), ckpt_path)
    return load_model(checkpoint_path=ckpt_path, num_classes=2, device="cpu")


def build_figure(output_path, tmp_dir):
    np.random.seed(SEED)

    image_path = Path(tmp_dir) / "synthetic_input.png"
    make_synthetic_image(image_path)

    model = make_random_model(tmp_dir)
    model.eval()

    tensor, original_np = preprocess_xray(str(image_path), image_size=IMAGE_SIZE)
    target_layer = get_target_layer(model)

    with GradCAM(model, target_layer) as cam:
        cam_array, explained_idx = cam.generate(tensor, class_idx=None)

    print(
        f"[cam] shape={cam_array.shape} min={cam_array.min():.3f} "
        f"max={cam_array.max():.3f} std={cam_array.std():.3f} "
        f"explained_idx={explained_idx}"
    )

    overlaid, colored_heatmap = overlay_heatmap(original_np, cam_array, alpha=0.4)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    panels = [
        (original_np, "Synthetic input (not an X-ray)"),
        (colored_heatmap, "Grad-CAM heatmap (random weights)"),
        (overlaid, "Overlay"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, pad=6)
        ax.axis("off")

    fig.suptitle(
        "DEMO of the visualisation pipeline: random-init DenseNet121, synthetic input\n"
        "Not a trained result. No diagnostic meaning.",
        fontsize=10,
        color="#333333",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    print(f"Demo figure saved to: {output_path.resolve()}")
    return output_path


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate the DEMO Grad-CAM figure (random weights, synthetic input)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        metavar="PATH",
        help=f"Output PNG path. Default: {DEFAULT_OUTPUT}",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp_dir:
        build_figure(args.output, tmp_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
