# Latent Diffusion for Image Generation

Deep learning coursework exploring image generation in two stages: implementing a convolutional variational autoencoder (VAE) for MNIST, then training an unconditional latent diffusion model to generate hot-dog images using a pretrained Stable Diffusion VAE.

**Best recorded result: 86.9% hot-dog classifier confidence for a generated image, using a custom U-Net without a bottleneck block.**

The [coursework notebook](dl_cw2.ipynb) contains the implementations, experiments, discussion, and saved outputs. This README brings together its main results.

## Hot-dog generation results

| Noise predictor | Parameters | Best classifier confidence | Checkpoint |
| --- | ---: | ---: | --- |
| U-Net without a bottleneck | 10,123,652 | **86.9%** | [best-model-0_869.pth](checkpoints/ldm/best-model-0_869.pth) |
| U-Net with a bottleneck | 16,025,988 | **74.6%** | [ldm_hotdogs_simple_unet_cls_best.pth](checkpoints/ldm/ldm_hotdogs_simple_unet_cls_best.pth) |

| Best saved image: without bottleneck | Best saved image: with bottleneck |
| :---: | :---: |
| <img src="results/ldm/best-u-net-0.869.png" width="224" alt="Best saved hot-dog image from the U-Net without a bottleneck, with 86.9% classifier confidence"> | <img src="results/ldm/ldm_sample_71_0.746.png" width="224" alt="Best saved hot-dog image from the U-Net with a bottleneck, with 74.6% classifier confidence"> |

Evaluation uses a provided pretrained food classifier, taking the probability assigned to the hot-dog category (class index 55). The training loop generates 16 images after each epoch and tracks the highest confidence observed for an individual image. These scores describe selected samples, rather than an accuracy or success rate over a test set.

The notebook records `Best generated hot dog (confidence: 0.869) at epoch 71` alongside a parameter count of 10,123,652. Its U-Net discussion explicitly records 86.9% without the bottleneck and 74.6% with it; the retained [DDPM training log](results/logs/train_ddpm.log) also records the 74.6% result. These are separate experiment results; the records do not establish a comparison with all other training settings held constant.

### Architecture

The latent diffusion pipeline combines a pretrained image representation with a custom noise predictor:

1. **Encode:** the VAE from `stabilityai/stable-diffusion-2-base` maps RGB images of shape `3 × 112 × 112` into scaled latent tensors of shape `4 × 14 × 14`.
2. **Train:** a DDPM adds Gaussian noise at a sampled timestep, and a U-Net learns to predict that noise using mean squared error. The linear noise schedule uses 1,000 timesteps, with beta increasing from `0.0001` to `0.02`.
3. **Generate:** starting from Gaussian noise in latent space, the DDPM repeatedly denoises the latent tensor. The pretrained VAE decodes the result into an image. Generation is unconditional, with no text prompts or classifier guidance.

The best-performing U-Net uses channel widths `128 → 256 → 512` on the downsampling path and `512 → 256 → 128` on the upsampling path, with concatenated skip connections. Each block combines convolutions, batch normalisation, LeakyReLU activations, and a projected timestep embedding. Timestep conditioning uses 256-dimensional sinusoidal embeddings. Downsampling uses strided convolutions; upsampling uses transposed convolutions.

**The best architecture omits both the construction and the forward-pass call of the additional bottleneck block.** Its implementation is preserved in [scripts/train_ddpm_no_bottleneck.py](scripts/train_ddpm_no_bottleneck.py), originally named `train_ddpm got 0_609.py`. Inspection of the downloaded best checkpoint confirms this architecture: its state dictionary contains 10,123,652 learned parameters and no bottleneck weights. The script now includes the optimizer and scheduler settings stored in that checkpoint.

The notebook's current `SimpleUnet` definition and [scripts/train_ddpm.py](scripts/train_ddpm.py) include the later bottleneck variant. The notebook retains the saved output from the earlier run, so its current model definition and best-result output describe different experiment states. The downloaded bottleneck checkpoints contain 16,025,988 parameters, confirming that they belong to a different architecture.

### Verified best-checkpoint metadata

All 85 state-dictionary tensor names and shapes match the no-bottleneck model and its diffusion buffers. The optimizer's parameter order and moment shapes also match. The downloaded `best-model-0_869.pth` records:

| Setting | Saved value |
| --- | --- |
| Epoch index | `71` (72 completed epochs) |
| Optimizer | Adam, betas `(0.9, 0.999)`, no weight decay |
| Initial learning rate | `0.0032` (`1e-4 × 32`) |
| Learning rate at save | `0.0008` |
| Scheduler | StepLR, step size `40`, gamma `0.25` |
| Scheduler epoch count | `72` |
| Optimizer updates | `20,304` for every trained parameter |
| Diffusion schedule | 1,000 timesteps, beta endpoints `0.0001` and `0.02` |

The epoch, scheduler, and optimizer counters agree: `72 × 282 = 20,304` updates, consistent with the recorded 9,000-image training set and batch size 32. Its internal archive name is `ldm_hotdogs_simple_unet_cls_best`, confirming that the best-checkpoint file was renamed after saving. The bottleneck best checkpoint also records epoch 71; its final checkpoint records epoch 319.

The checkpoint does not identify the original launch script, planned total epochs, or gradient-clipping setting. The updated no-bottleneck script uses the notebook's 250-epoch target and gradient clipping at norm 1.0. The **86.9% confidence remains the result recorded in the notebook**; the historical checkpoint does not store the classifier score, and this inspection does not rerun image generation or classifier evaluation.

### Diffusion and generated samples

The notebook visualises the forward process by adding increasing amounts of noise to an encoded hot-dog image and decoding the intermediate latents:

![Forward diffusion visualisation decoded through the pretrained VAE](results/figures/forward-diffusion.png)

The following 36-image grid is the notebook's final saved sample visualisation, produced with the **bottleneck variant**. It shows the variation in sample quality beyond a single selected image.

<img src="results/figures/ldm-samples.png" width="640" alt="Thirty-six generated hot-dog images from the notebook's final bottleneck-model visualisation">

## MNIST VAE

The first part implements a convolutional encoder and decoder, Gaussian latent distributions, and the reparameterisation trick. The recorded 32-dimensional MNIST model has **823,425 parameters**. Training combines binary cross-entropy reconstruction loss with a KL-divergence term.

The notebook explores the tradeoff between reconstruction quality and latent regularisation using different beta weights and KL annealing, then examines reconstructions, random samples, t-SNE projections, and interpolation through latent space.

| Test inputs | Reconstructions |
| :---: | :---: |
| ![MNIST test inputs](results/figures/mnist-inputs.png) | ![MNIST VAE reconstructions](results/figures/mnist-reconstructions.png) |

Samples decoded from random latent vectors:

<img src="results/figures/mnist-samples.png" width="480" alt="A grid of 256 handwritten digits generated by the MNIST VAE">

### Loss and latent-space experiments

The saved loss plots compare fixed beta values of 1 and 5, and annealing beta to 5 over 10 epochs. They track training and test reconstruction, KL, and total losses. The notebook discusses posterior collapse under excessive KL regularisation and the motivation for annealing.

| Fixed beta = 1 | Fixed beta = 5 |
| :---: | :---: |
| ![MNIST VAE losses with beta equal to one](results/figures/mnist-loss-beta1.png) | ![MNIST VAE losses with beta equal to five](results/figures/mnist-loss-beta5.png) |

<details>
<summary>KL annealing experiment</summary>

![MNIST VAE losses when annealing beta to five over ten epochs](results/figures/mnist-loss-annealing.png)

</details>

Interpolating between two encoded MNIST digits produces the following sequence:

![Interpolation between two MNIST images through the learned latent space](results/figures/mnist-interpolation.png)

The coursework also applies a small VAE to hot-dog images before moving to the pretrained Stable Diffusion VAE. The pretrained representation supports the following interpolation between hot-dog images:

![Interpolation between hot-dog images through the pretrained VAE latent space](results/figures/sd-vae-interpolation.png)

All figures in `results/figures/` were extracted directly from the notebook's saved PNG outputs, without rerunning the experiments or altering the images. The MNIST figures come from Parts 1.2 and 1.3; the pretrained-VAE interpolation, forward diffusion, and final generation grid come from Part 2.

## Repository layout

```text
.
├── README.md
├── dl_cw2.ipynb                    # Main coursework notebook and saved results
├── scripts/
│   ├── train_ddpm.py               # U-Net experiment with a bottleneck
│   ├── train_ddpm_no_bottleneck.py  # Preserved architecture used for the best result
│   ├── vae_train_mnist.py
│   └── archive/
│       └── train_ddpm_old.py       # Earlier experiment
├── checkpoints/                    # Original checkpoint filenames; Git LFS
│   ├── ldm/
│   ├── vae/
│   └── classifier/
├── results/
│   ├── figures/                    # Selected outputs extracted from the notebook
│   ├── ldm/                        # Original generated images and input grids
│   ├── vae/                        # Original VAE input images
│   └── logs/                       # Original VAE and DDPM training logs
└── archive/
    ├── huggingface_cache/          # Original tracked cache files
    └── otter.log                   # Original coursework grading log
```

The original notebook outputs, model architectures, checkpoints, images, and logs are retained. Existing code received path updates for this layout; the no-bottleneck training script also received the checkpoint-confirmed scheduler configuration and corrected checkpoint handling described below.

## Exploring the coursework

Start with the [notebook](dl_cw2.ipynb) to inspect the saved experiments. The README figures can be viewed without downloading the checkpoints or running training.

To revisit training:

1. Use a Python environment with PyTorch, torchvision, NumPy, Matplotlib, Jupyter, ipywidgets, tqdm, Hugging Face Hub, and Diffusers. The notebook's setup cell lists its additional coursework dependencies. The preserved latent-diffusion implementation expects a CUDA GPU.
2. Obtain the [coursework utilities](https://github.com/bkainz/icl_dl_cw2_utils), which supply the dataset loader and classifier interface, in the repository root as `icl_dl_cw2_utils/`. Training data is downloaded through the coursework loader.
3. Retrieve the checkpoint files with Git LFS. A checkout containing small text pointers still needs the underlying LFS objects. Once Git LFS is installed, run `git lfs pull --include="checkpoints/**"`.
4. Configure the notebook or script's setup block for your machine: set `WORKING_ENV` appropriately and point `content_path` at this repository root and `data_path` at your local data directory. Run from the repository root; for example, `python -m scripts.train_ddpm_no_bottleneck` or `python -m scripts.vae_train_mnist`. The scripts retain the original coursework environment setup.
5. For the best-result architecture, use the no-bottleneck implementation, or omit both `self.bottleneck = Block(...)` and `x = self.bottleneck(x, t)` in the notebook. To continue from `checkpoints/ldm/best-model-0_869.pth`, set `load_checkpoint = True` in the no-bottleneck script. It restores the model, optimizer, and scheduler and starts at epoch index 72. Change `checkpoint_path` to resume a subsequent run instead.

The no-bottleneck script writes new checkpoints to `checkpoints/ldm/ldm_hotdogs_no_bottleneck.pth` and `checkpoints/ldm/ldm_hotdogs_no_bottleneck_best.pth`, and new images to `results/ldm/no_bottleneck/`. It saves the current model, optimizer, scheduler, and best confidence together, leaving the original experiment files intact. The historical best checkpoint has no confidence field, so resuming it starts confidence tracking afresh.

The notebook retains its original execution history and experimental code, including a best-checkpoint save before the current iteration's `state` dictionary is constructed. The updated script constructs that state before saving either checkpoint. The downloaded best checkpoint's epoch and counters are internally consistent; the historical notebook ordering does not establish that this particular checkpoint has stale metadata. No training or numerical reproduction of the recorded scores was performed for this update.

## Acknowledgements

This project was completed as deep learning coursework. The course supplied the notebook scaffold, supporting utilities, pretrained VAE wrapper, and evaluation classifier. The implementation work includes the convolutional VAE, DDPM schedules and denoising process, U-Net noise predictor, training experiments, and analysis. The latent diffusion stage uses pretrained VAE weights from `stabilityai/stable-diffusion-2-base`.
