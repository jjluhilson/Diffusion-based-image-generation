"""Generate one hot-dog image using the best coursework checkpoint."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAE = "stabilityai/sd-vae-ft-mse"
DEFAULT_VAE_REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/ldm/best-model-0_869.pth"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/ldm/generated_hotdog.png"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Score the image with the notebook classifier",
    )
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/classifier/hotdogdetect_checkpoint.pth",
    )
    parser.add_argument(
        "--vae", default=DEFAULT_VAE, help="VAE model ID or local folder"
    )
    args = parser.parse_args()

    checkpoints = [args.checkpoint]
    if args.evaluate:
        checkpoints.append(args.classifier_checkpoint)
    for checkpoint_path in checkpoints:
        if not checkpoint_path.is_file():
            parser.error(
                f"Checkpoint not found: {checkpoint_path}. Download it with Git LFS."
            )
        with checkpoint_path.open("rb") as checkpoint_file:
            if checkpoint_file.read(80).startswith(
                b"version https://git-lfs.github.com/spec"
            ):
                parser.error(
                    f"{checkpoint_path} is an LFS pointer. Run git lfs pull first."
                )

    import torch
    from diffusers import AutoencoderKL
    from ldm_model import DDPM
    from torchvision.utils import save_image

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu."
        )
    if device == "cpu":
        # Small latent maps are slower with excessive CPU threading.
        torch.set_num_threads(min(4, torch.get_num_threads()))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ddpm = DDPM(checkpoint["model_state_dict"]).to(device).eval()
    del checkpoint

    # These are the same VAE weights used by stable-diffusion-2-base in the notebook.
    vae_options = {"revision": DEFAULT_VAE_REVISION} if args.vae == DEFAULT_VAE else {}
    vae = (
        AutoencoderKL.from_pretrained(
            args.vae,
            sample_size=512,
            use_safetensors=True,
            low_cpu_mem_usage=False,
            **vae_options,
        )
        .to(device)
        .eval()
    )

    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Use full float32 precision to limit CPU/CUDA numerical differences.
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    print(
        f"Generating an image on {device} with {ddpm.n_T} denoising steps...",
        flush=True,
    )
    with torch.inference_mode():
        latent = ddpm.sample(1, (4, 14, 14), device, generator=generator)
        # Decode and rescale exactly as in the notebook's VAE.decode method.
        image = vae.decode(latent / vae.config.scaling_factor, return_dict=False)[0]
        image = ((1 + image) * 0.5).clip(0, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(image, args.output)
    print(f"Saved image to {args.output}")

    if args.evaluate:
        del ddpm, vae
        from evaluate_hotdog import evaluate_image

        try:
            confidence = evaluate_image(
                image.detach(), args.classifier_checkpoint, device
            )
        except ImportError as error:
            parser.error(
                f"Could not import the notebook classifier: {error}. "
                "Follow the optional evaluation setup in README.md."
            )
        print(f"Hot-dog classifier confidence: {confidence:.1%}")


if __name__ == "__main__":
    main()
