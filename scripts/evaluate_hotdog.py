"""Evaluate an image using the coursework's pretrained HotDogClassifier."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/classifier/hotdogdetect_checkpoint.pth"
SAVED_IMAGE_NOTE = (
    "Recorded training scores were measured on floating-point image tensors. "
    "Scores for saved images can differ after 8-bit pixel rounding; hardware "
    "and library versions can also affect confidence."
)


def evaluate_image(image, checkpoint_path, device):
    """Return the hot-dog class probability for a batch containing one RGB image."""
    import torch

    # The coursework utilities are cloned into the repository root.
    sys.path.insert(0, str(ROOT))
    from icl_dl_cw2_utils.utils.food_resnet import HotDogClassifier

    with TemporaryDirectory(prefix="hotdog-classifier-") as directory:
        classifier_checkpoint = checkpoint_path
        if device == "cpu":
            # The wrapper cannot remap CUDA tensors when loading a checkpoint.
            # Make a temporary CPU copy of the same weights for its constructor.
            state = torch.load(
                classifier_checkpoint, map_location="cpu", weights_only=True
            )["model_state_dict"]
            classifier_checkpoint = Path(directory) / "hotdogdetect_checkpoint.pth"
            torch.save({"model_state_dict": state}, classifier_checkpoint)
            del state
        hotdogclassifier = HotDogClassifier(
            checkpoint_path=classifier_checkpoint, device=device
        )
    with torch.inference_mode():
        _, probabilities, _ = hotdogclassifier.predict(image)
    return probabilities[0, 55].item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=SAVED_IMAGE_NOTE)
    parser.add_argument("image", type=Path, help="Path to the image to evaluate")
    parser.add_argument(
        "--classifier-checkpoint", type=Path, default=DEFAULT_CHECKPOINT
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not args.classifier_checkpoint.is_file():
        parser.error(
            f"Checkpoint not found: {args.classifier_checkpoint}. Download it with Git LFS."
        )
    with args.classifier_checkpoint.open("rb") as checkpoint_file:
        if checkpoint_file.read(80).startswith(
            b"version https://git-lfs.github.com/spec"
        ):
            parser.error(
                "Classifier checkpoint is an LFS pointer. Run git lfs pull first."
            )

    import torch
    from PIL import Image
    from torchvision.transforms import ToTensor

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu."
        )
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    try:
        with Image.open(args.image) as image:
            tensor = ToTensor()(image.convert("RGB")).unsqueeze(0)
    except OSError as error:
        parser.error(f"Could not read image {args.image}: {error}")

    try:
        confidence = evaluate_image(tensor, args.classifier_checkpoint, device)
    except ImportError as error:
        parser.error(
            f"Could not import the notebook classifier: {error}. "
            "Follow the optional evaluation setup in README.md."
        )
    print(f"Hot-dog classifier confidence: {confidence:.1%}")
    print(f"Note: {SAVED_IMAGE_NOTE}")


if __name__ == "__main__":
    main()
