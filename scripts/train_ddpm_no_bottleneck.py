"""Train the no-bottleneck U-Net used by best-model-0_869.pth.

The downloaded checkpoint confirms 10,123,652 parameters, epoch 71, Adam with
initial lr=0.0032, and StepLR(step_size=40, gamma=0.25). The 250-epoch target
and gradient clipping follow the notebook; neither is recorded in the checkpoint.
Set load_checkpoint=True below to resume from the downloaded best checkpoint.
"""


import tqdm
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, sampler

from icl_dl_cw2_utils.utils.hotdogdataset import DLHotDogDataset
from torchvision import transforms, datasets
from torchvision.utils import save_image, make_grid


# Check available CUDA devices and memory
if torch.cuda.is_available():
    num_devices = torch.cuda.device_count()
    for i in range(num_devices):
        device = torch.cuda.device(i)
        total_mem = torch.cuda.get_device_properties(i).total_memory / 1024**3  # Convert to GB
        allocated_mem = torch.cuda.memory_allocated(i) / 1024**3  # Convert to GB
        free_mem = total_mem - allocated_mem

        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"Total Memory: {total_mem:.1f}GB")
        print(f"Allocated Memory: {allocated_mem:.1f}GB")
        print(f"Free Memory: {free_mem:.1f}GB")

        if free_mem < 8:
            print(f"Warning: GPU {i} has less than 8GB of free VRAM!")
        else:
            print(f"Using GPU {i} with {free_mem:.1f}GB free VRAM")
            break
    device = torch.device(f"cuda:{i}")
else:
    print("Warning: No CUDA devices available - running on CPU only")
    device = torch.device("cpu")


WORKING_ENV = 'LABS' # Can be LABS, COLAB, PAPERSPACE, SAGEMAKER
USERNAME = 'jl3821' # If working on Lab Machines - Your college username
assert WORKING_ENV in ['DOCCLUSTER', 'LABS', 'COLAB', 'LOCAL']

if WORKING_ENV == 'LABS' or WORKING_ENV == 'DOCCLUSTER':
    content_path = f'/vol/bitbucket/{USERNAME}/DL_CW_2_jl3821/' # You may want to change this
    data_path = f'/vol/bitbucket/{USERNAME}/DL_CW_2_jl3821/data'
    # Your python env and training data should be on bitbucket
    if 'vol/bitbucket' not in content_path or 'vol/bitbucket' not in data_path:
        import warnings
        warnings.warn(
           'It is best to create a dir in /vol/bitbucket/ otherwise you will quickly run into memory issues')

elif WORKING_ENV == 'LOCAL':
    content_path = f'./dl/dl_cw2/' # You may want to change this
    data_path = f'./dl/data'
    os.makedirs(content_path, exist_ok=True)
    os.makedirs(data_path, exist_ok=True)
    # Your python env and training data should be on bitbucket
    if './dl/dl_cw2/' not in content_path or './dl/data' not in data_path:
        import warnings
        warnings.warn(
           'You know best what to do on your local machine')

else:
  raise NotImplementedError()

content_path = Path(content_path)
os.makedirs(content_path/'results/vae/', exist_ok=True)
os.makedirs(content_path/'checkpoints/vae/', exist_ok=True)
os.makedirs(content_path/'results/ldm/', exist_ok=True)
os.makedirs(content_path/'checkpoints/ldm/', exist_ok=True)
print(content_path)

import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def show(img):
    npimg = img.cpu().numpy()
    plt.axis('off')
    plt.imshow(np.transpose(npimg, (1,2,0)))

# We set a random seed to ensure that your results are reproducible.
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
torch.manual_seed(0)

device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")

GPU = True # Choose whether to use GPU
if GPU:
    device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cpu")
    print('you are using only the CPU. Please make sure that you train models on a GPU.')
print(f'Using {device}')


import os
cache_path = os.path.join(data_path, "cache")
print('Caching models in', cache_path)
os.environ['XDG_CACHE_HOME'] = cache_path
os.environ['HF_HOME'] = cache_path

import torch
from PIL import Image
from torchvision import transforms
from diffusers import AutoencoderKL
import matplotlib.pyplot as plt
from torch.optim import Adam
from typing import Dict, Tuple
from tqdm import tqdm

from torchvision import transforms
import numpy as np
from typing import Any, Callable, Optional, Tuple, Union
from pathlib import Path


from huggingface_hub import login, HfFolder

# Get token from environment variable or prompt user to login
manual_token = "***REMOVED***"
if manual_token is None:
    token = HfFolder.get_token()
    if token is None:
        print("Please login to Hugging Face to get a token")
        login(add_to_git_credential=True)
else:
    token = manual_token
    login(token=token, add_to_git_credential=True)


#a wrapper for Stable Diffusion's VAEs
class VAE:
    def __init__(self, device="cuda") -> None:
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/stable-diffusion-2-base", subfolder="vae",
        )

        vae = vae.to(device)
        self.vae = vae

    def __call__(self, x):
        # assumes 0-1 normalized image
        single_image = False
        if len(x.size()) == 3:
            single_image = True
            x = x.unsqueeze(dim=0)

        if x.min() >= 0:
            x = x * 2 - 1

        with torch.no_grad():
            encode = self.vae.encode(x.cuda())
            batch = encode.latent_dist.sample() *  self.vae.config.scaling_factor
        if single_image:
            batch = batch.squeeze(dim=0)
        return batch

    def encode(self, x):
        return self(x)

    def decode(self, z):
        """
        returns: decode image"""
        if len(z.size()) == 3:
            z = z.unsqueeze(dim=0)
        with torch.no_grad():
            x = self.vae.decode(z / self.vae.config.scaling_factor, return_dict=False)[0]

        x = ((1 + x) * 0.5).clip(0, 1)
        return x

sd_vae = VAE()


# Import required libraries for dataset handling
from icl_dl_cw2_utils.utils.hotdogdataset import DLHotDogDataset
from torch.utils.data import DataLoader

# Define image size and batch size parameters
# Using larger images since we don't need to train the VAE anymore
image_size_ = 112  # Target image size after transforms
batch_size = 32    # Number of images per batch

# Define image transformations for training data
# First resize to 128 then center crop to ensure consistent sizing
transform_ = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(image_size_),
    transforms.ToTensor()
])

# Define image transformations for test data
transform_test_ = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((image_size_, image_size_))
])

# Load training and test datasets with the defined transforms
hotdogdata_train_256 = DLHotDogDataset(root=data_path, transform=transform_, split='train', preload=True)
hotdogdata_test_256 = DLHotDogDataset(root=data_path, transform=transform_, split='test', preload=True)

hotdogdata_loader_train_112 = DataLoader(hotdogdata_train_256, batch_size, shuffle=True, num_workers=8)
hotdogdata_loader_test_112 = DataLoader(hotdogdata_test_256, batch_size, shuffle=True, num_workers=8)

# Get a batch of test images to verify dimensions
data_iter = iter(hotdogdata_loader_test_112)
images, _ = next(data_iter)
print(f"Batch shape: {images.shape} (batch_size, channels, height, width)")

# Calculate and display dataset statistics
hotdogdata_mean, hotdogdata_std_dev = hotdogdata_train_256.calculate_mean_and_std()
print(f'Dataset statistics:')
print(f'Mean pixel value: {hotdogdata_mean:.4f}')
print(f'Standard deviation: {hotdogdata_std_dev:.4f}')


def ddpm_schedules(beta1: float, beta2: float, T: int) -> Dict[str, torch.Tensor]:
    """
    Returns pre-computed schedules for DDPM sampling and training process.
    
    Args:
        beta1: Starting value of noise schedule (must be between 0 and 1)
        beta2: Ending value of noise schedule (must be between beta1 and 1)
        T: Number of timesteps in the diffusion process
        
    Returns:
        Dict containing the following tensors of shape (T+1,):
            alpha_t: The alpha schedule values
            oneover_sqrta: 1/sqrt(alpha_t) for scaling in diffusion process
            sqrt_beta_t: sqrt(beta_t) for noise scaling
            alphabar_t: The cumulative product of (1-beta) 
            sqrtab: sqrt(alphabar_t) for x0 coefficient
            sqrtmab: sqrt(1-alphabar_t) for epsilon coefficient
            mab_over_sqrtmab: (1-alpha_t)/sqrt(1-alphabar_t) for posterior variance
    """
    assert beta1 < beta2 < 1.0, "beta1 and beta2 must be in (0, 1)"
    t = torch.arange(0, T+1).float()
    beta_t = beta1 + (beta2 - beta1) * t / T
    alpha_t = 1 - beta_t
    oneover_sqrta = alpha_t.rsqrt()
    sqrt_beta_t = beta_t.sqrt()
    alphabar_t = torch.cumprod(alpha_t, dim=0)
    sqrtab = alphabar_t.sqrt()
    sqrtmab = (1-alphabar_t).sqrt()
    mab_over_sqrtmab_inv = (1 - alpha_t) / (1 - alphabar_t).sqrt()


    return {
        "alpha_t": alpha_t,  # \alpha_t
        "oneover_sqrta": oneover_sqrta,  # 1/\sqrt{\alpha_t}
        "sqrt_beta_t": sqrt_beta_t,  # \sqrt{\beta_t}
        "alphabar_t": alphabar_t,  # \bar{\alpha_t}
        "sqrtab": sqrtab,  # \sqrt{\bar{\alpha_t}}
        "sqrtmab": sqrtmab,  # \sqrt{1-\bar{\alpha_t}}
        "mab_over_sqrtmab": mab_over_sqrtmab_inv,  # (1-\alpha_t)/\sqrt{1-\bar{\alpha_t}}
    }


import torch
import torch.nn as nn
import math

class Block(nn.Module):
    """
    A basic building block for the U-Net architecture that processes both spatial and temporal information.
    
    Args:
        in_ch (int): Number of input channels
        out_ch (int): Number of output channels 
        time_emb_dim (int): Dimension of time embedding
        up (bool): If True, uses transposed convolution for upsampling. If False, uses regular convolution for downsampling
    """
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_fc = nn.Linear(time_emb_dim, out_ch)

        # U-Net order
        # Conv1 - increases channels, 3x3. Image -2
        # Batch norm
        # ReLU
        # Conv2 - channels maintain, 3x3. Image -2
        # Batch norm
        # ReLU
        # Transform - maxpool or up-conv. 2x2

        if up:
            self.conv1 = nn.Conv2d(2*in_ch, out_ch, 3, padding=1) # for the concatenated data

            # bad fix, but works for now
            if (out_ch == 256):
                self.transform = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride=2, output_padding=1)
            else:
                self.transform = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride=2)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        # define both for gradient purposes
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu1 = nn.LeakyReLU(negative_slope=0.1)
        self.relu2 = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x, t):
        """
        Forward pass of the block.
        
        Args:
            x (torch.Tensor): Input feature maps
            t (torch.Tensor): Time embeddings
            
        Returns:
            torch.Tensor: Transformed feature maps
        """
        h = self.relu1(self.bnorm1(self.conv1(x)))
        time_emb = self.time_fc(t)

        # Add two dummy spatial dimensions to match feature map
        time_emb = time_emb[(..., ) + (None, ) * 2]
        # Add time information to features
        h = h + time_emb

        # Second Conv + Norm + Activation
        h = self.relu2(self.bnorm2(self.conv2(h)))
        h = self.transform(h)

        return h

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Creates sinusoidal positional embeddings for time steps.
    Uses alternating sine and cosine functions at different frequencies.
    
    Args:
        dim (int): Dimension of the embeddings
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim


    def positionalencoding1d(self, d_model, timesteps):
        """
        :param d_model: dimension of the model
        :param length: length of positions
        :return: length*d_model position matrix
        """

        time_device = timesteps.device

        if d_model % 2 != 0:
            raise ValueError("Cannot use sin/cos positional encoding with "
                            "odd dim (got dim={:d})".format(d_model))

        # Ensure timesteps is a 1D tensor
        timesteps = timesteps.flatten()
        pe = torch.zeros(len(timesteps), d_model, device=time_device)

        div_term = torch.exp((torch.arange(0, d_model, 2, dtype=torch.float, device=time_device) *
                        -(math.log(10000.0) / d_model)))
        pe[:, 0::2] = torch.sin(timesteps.unsqueeze(1).float() * div_term)
        pe[:, 1::2] = torch.cos(timesteps.unsqueeze(1).float() * div_term)
        return pe


    def forward(self, time):
        """
        Compute positional embeddings for given timesteps.
        
        Args:
            time (torch.Tensor): Tensor of timesteps
            
        Returns:
            torch.Tensor: Position embeddings of shape (batch_size, dim)
        """
        embeddings = self.positionalencoding1d(self.dim, time)
        return embeddings

class SimpleUnet(nn.Module):
    """
    A simplified variant of the Unet architecture for diffusion models.
    Includes time conditioning and skip connections.
    
    Args:
        in_channels (int): Number of input image channels
    """
    def __init__(self, in_channels=4):
        super().__init__()
        image_channels = in_channels
        down_channels = (128, 256, 512)  # Limited the downsampling stages
        up_channels = (512, 256, 128)
        out_dim = in_channels
        time_emb_dim = 256

        # Time embedding layers
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )


        # Initial projection of image
        self.conv0 =  nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        # Downsampling path
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim)
                                   for i in range(len(down_channels)-1)])


        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True)
                                 for i in range(len(up_channels)-1)])

        # Final projection to output channels - 1x1 convolution
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)


    def forward(self, x, timestep):
        """
        Forward pass of the U-Net.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)
            timestep (torch.Tensor): Current timestep for conditioning
            
        Returns:
            torch.Tensor: Output tensor of same shape as input
        """
        t = self.time_mlp(timestep)
        x = self.conv0(x)

        residual_inputs = []
        # Downsampling path
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)


        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1)  # Skip connection
            x = up(x, t)

        return self.output(x)

# Test the model, your latent input shape will only be [4,14,14], which means that kernel sizes can quickly get larger than input sizes
input_tensor = torch.randn(1, 4, 14, 14)
timestep = torch.tensor([1.0])

UNetModel = SimpleUnet()
output = UNetModel(input_tensor, timestep)
print("Output shape:", output.shape)
print("Num params: ", sum(p.numel() for p in UNetModel.parameters()))


import torch
import torch.distributions as dist

class DDPM(nn.Module):
    """
    Denoising Diffusion Probabilistic Model (DDPM) implementation.
    
    This class implements the DDPM as described in "Denoising Diffusion Probabilistic Models" 
    (Ho et al., 2020). The model learns to reverse a gradual noising process.
    
    Args:
        eps_model (nn.Module): The neural network that predicts noise at each timestep
        betas (Tuple[float, float]): Beta schedule parameters (β_start, β_end)
        n_T (int): Number of timesteps in the diffusion process
        criterion (nn.Module): Loss function for training, defaults to MSELoss
    """
    def __init__(
        self,
        eps_model: nn.Module,
        betas: Tuple[float, float],
        n_T: int,
        criterion: nn.Module = nn.MSELoss()
    ) -> None:
        super(DDPM, self).__init__()
        self.eps_model = eps_model

        # register_buffer allows us to freely access these tensors by name. It helps device placement.
        for k, v in ddpm_schedules(betas[0], betas[1], n_T).items():
            self.register_buffer(k, v)

        self.n_T = n_T
        self.criterion = criterion

        # Initialize with dataset statistics for potentially better starting point
        mean =  0.04640255868434906
        std_dev = 0.8382343649864197
        self.normal_dist = dist.Normal(mean, std_dev)


    def forward(self, x: torch.Tensor, t: torch.Tensor = None) -> torch.Tensor:
        """
        Performs forward diffusion and predicts the noise added at timestep t.
        
        This implements Algorithm 1 from the DDPM paper:
        1. Sample a random timestep t
        2. Sample random noise ε
        3. Create noised input x_t using the noise schedule
        4. Predict the noise using the model
        5. Return the loss between predicted and actual noise
        
        Args:
            x (torch.Tensor): Input images/data
            t (torch.Tensor, optional): Specific timestep. If None, randomly sampled.
            
        Returns:
            Tuple containing:
            - Loss between predicted and actual noise
            - The sampled noise (eps)
            - The noised input at timestep t (x_t)
        """
        # Step 1: Sample timestep t if not provided
        if t is None:
            t = torch.randint(1, self.n_T + 1, (x.shape[0],), device=device)
        else:
            t = torch.tensor([t], device=device).repeat(x.shape[0])


        eps = torch.randn_like(x)  # ε ~ N(0, 1)


        x_t = self.sqrtab[t].view(-1, 1, 1, 1) * x + self.sqrtmab[t].view(-1, 1, 1, 1) * eps

        eps_pred = self.eps_model(x_t, t / self.n_T)  # Normalize t to [0, 1]
        loss = self.criterion(eps_pred, eps)

        return loss, eps, x_t

    def sample(self, n_sample: int, size, device, t = 0) -> torch.Tensor:
        """
        Samples new images using the trained diffusion model.
        
        Implements Algorithm 2 from the DDPM paper - the reverse diffusion process.
        Starting from pure noise, gradually denoise to generate new samples.
        
        Args:
            n_sample (int): Number of samples to generate
            size (tuple): Size of each sample
            device: Device to generate samples on
            t (int): Starting timestep (default=0)
            
        Returns:
            torch.Tensor: Generated samples
        """
        # Start from pure noise
        x_i = torch.randn(n_sample, *size).to(device)  # x_T ~ N(0, 1)

        # Gradually denoise the samples
        for i in range(self.n_T, t, -1):
            # Create timestep tensor
            t_tensor = torch.tensor([i], device=device).repeat(n_sample)
            t_tensor = t_tensor / self.n_T  # Normalize to [0, 1]

            # Predict noise
            eps_pred = self.eps_model(x_i, t_tensor)

            mu_theta = self.oneover_sqrta[i].view(-1, 1, 1, 1) * (x_i -  self.mab_over_sqrtmab[i].view(-1, 1, 1, 1) * eps_pred)
            z = torch.randn_like(x_i) if i > 1 else 0  # No noise at last step
            x_i = mu_theta + self.sqrt_beta_t[i].view(-1, 1, 1, 1) * z
        return x_i


import torch.distributions as dist

# Helper function to display tensor images
def show_tensor_image(image):
    reverse_transforms = transforms.Compose([
        transforms.ToPILImage(),
    ])
    # Take first image of batch
    if len(image.shape) == 4:
        image = image[0, :, :, :]
    plt.imshow(reverse_transforms(image))

# Set up DDPM model parameters
print("Setting up DDPM model with 1000 timesteps...")
T = 1000


ddpm = DDPM(
    eps_model=SimpleUnet(),
    betas=(1e-4, 0.02),
    n_T=T
).to(device)

# Get a sample image and encode it to latent space
print("\nStep 1: Loading and encoding a sample hot dog image")
image = next(iter(hotdogdata_loader_test_112))[0]
print(f"Original image shape: {image.shape}")

image = image.to(device)

emb = sd_vae.encode(image)

latent_shape = emb.shape
print(f"Encoded latent shape: {emb.shape}")

# Visualize forward diffusion process
print("\nStep 2: Visualizing forward diffusion process over time")
print("Creating plot with 10 timesteps from t=0 to t=T...")
plt.figure(figsize=(20,2))
plt.axis('off')
num_images = 10
stepsize = int(T/num_images)

# Apply noise gradually and show results
print("\nStep 3: Applying noise gradually and decoding at each step...")
for idx in range(0, T, stepsize):
    t = torch.tensor([idx], device=device)

    plt.subplot(1, num_images + 1, int(idx/stepsize) + 1)
    plt.axis('off')

    _, _, img = ddpm(emb, t)
    img = sd_vae.decode(img)
    show_tensor_image(img)
print("\nVisualization complete - observe how the image becomes increasingly noisy over time")


from icl_dl_cw2_utils.utils.food_resnet import HotDogClassifier
hotdogclassifier = HotDogClassifier(checkpoint_path=content_path/'checkpoints/classifier/hotdogdetect_checkpoint.pth')


# ===== 1. Setup Model Architecture and Parameters =====
# Initialize shapes by processing a sample image through VAE
sample_image = next(iter(hotdogdata_loader_train_112))[0]
with torch.no_grad():
    emb = sd_vae.encode(sample_image)
emb_shape = emb.shape  # Shape of the latent embedding
img_shape = sample_image.shape   # Shape of the input image
latent_shape = emb.shape   # Final latent shape for model input
print("Input image shape (batch_size, channels, height, width):", img_shape)
print("VAE encoded latent shape:", emb_shape)
print("Final latent shape for model input:", latent_shape)

# ===== 2. Model Selection =====
# Choose between SimpleEpsModel (faster convergence) or SimpleUnet (better quality)
rn_rn_model = None
model_choice = 1  # 0 for SimpleEpsModel, 1 for SimpleUnet

if model_choice == 0:
    # SimpleEpsModel: Faster initial convergence (~20 epochs)
    eps_model = ...
    rn_rn_model = eps_model.to(device)
    print("SimpleEpsModel total trainable parameters:", sum(p.numel() for p in eps_model.parameters()))
    model_path = content_path/'checkpoints/ldm/ldm_hotdogs_dummyeps.pth'
elif model_choice == 1:
    # SimpleUnet: Better final quality but slower convergence (~30 epochs)
    simple_unet = SimpleUnet(in_channels=latent_shape[1])
    rn_rn_model = simple_unet.to(device)
    print("SimpleUnet total trainable parameters:", sum(p.numel() for p in simple_unet.parameters()))
    model_path = content_path/'checkpoints/ldm/ldm_hotdogs_no_bottleneck.pth'

# Keep new checkpoints and samples separate from the original experiment files.
best_model_path = content_path/'checkpoints/ldm/ldm_hotdogs_no_bottleneck_best.pth'
sample_path = content_path/'results/ldm/no_bottleneck'
sample_path.mkdir(parents=True, exist_ok=True)

# ===== 3. Initialize DDPM and Optimizer =====
print("Initializing DDPM model and optimizer...")
lr = 1e-4 * batch_size  # Learning rate scaled by batch size
T = 1000
ddpm = DDPM(
    eps_model=simple_unet,
    betas=(1e-4, 0.02),
    n_T=T
).to(device)
optim = torch.optim.Adam(ddpm.parameters(), lr=lr)
lr_step_size = 40
lr_gamma = 0.25
scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=lr_step_size, gamma=lr_gamma)
n_epoch = 250  # Planned total from the notebook; the best checkpoint completed 72 epochs.


# ===== 4. Checkpoint Loading (Optional) =====
lastepoch = 0
load_checkpoint = False
checkpoint_path = content_path/'checkpoints/ldm/best-model-0_869.pth'
if load_checkpoint:
    print("Loading existing model checkpoint from:", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    ddpm.load_state_dict(checkpoint['model_state_dict'])
    optim.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    lastepoch = checkpoint['epoch'] + 1
    print("Resuming at epoch:", lastepoch)

ddpm.to(device)

# ===== 5. Training Loop =====
# Initialize tracking variables
example = None
input_sample = None
best_hd_prob = float(checkpoint.get('best_hd_prob', 0.0)) if load_checkpoint else 0.0
best_hd_image = None

# Initialize widgets
import ipywidgets as widgets
from IPython.display import display, clear_output

# Progress bar to track training progress across epochs
progress_bar = widgets.FloatProgress(
    value=0,
    min=0,
    max=n_epoch,
    description=f'Training ({lastepoch}/{n_epoch} epochs):',
    style={'description_width': 'initial'}
)
loss_text = widgets.HTML(value='Current loss: -')
image_output = widgets.Output()
display(widgets.VBox([progress_bar, loss_text, image_output]))

# Main training loop
for i in range(lastepoch, n_epoch):
    # Training phase
    ddpm.train()
    batch_pbar = tqdm(hotdogdata_loader_train_112, leave=False)
    loss_ema = None
    loss_comb_ema = None

    # Process each batch
    for x, _ in batch_pbar:
        optim.zero_grad()
        # Move x to the device (e.g., GPU)
        x = x.to(device)

        # Zero the gradients
        optim.zero_grad()

        with torch.no_grad():
            latent = sd_vae.encode(x)

        # Forward pass through DDPM
        loss, _, _ = ddpm(latent)

        # Backward pass and optimization
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)

        # Update exponential moving average of the loss
        loss_ema = loss.item() if loss_ema is None else 0.9 * loss_ema + 0.1 * loss.item()

        batch_pbar.set_description(f"Training loss (EMA): {loss_ema:.4f}")
        optim.step()
    # Update progress widgets
    progress_bar.value = i
    progress_bar.description = f'Training ({i+1}/{n_epoch} epochs):'
    loss_text.value = f'Current loss: {loss_ema:.4f}'

    scheduler.step()

    # ===== 6. Evaluation and Sample Generation =====
    ddpm.eval()
    with torch.no_grad():
        # Generate samples
        xh = ddpm.sample(16, (latent_shape[1], latent_shape[2], latent_shape[3]), device)
        xh = sd_vae.decode(xh)

        # Save generated and input samples
        grid = make_grid(xh, nrow=4)
        save_image(grid, sample_path/f'ldm_sample_{i}.png')
        grid1 = make_grid(x, nrow=4)
        save_image(grid1, sample_path/f'input_sample_{i}.png')

        # Evaluate with hotdog classifier
        predictions, probabilities, top5_accuracy = hotdogclassifier.predict(xh.detach())

        # Track best results
        example = xh
        input_sample = x
        column_55_values = probabilities[:, 55]
        best_hd_prob_idx = torch.argmax(column_55_values)
        best_hd_prob_current = torch.max(column_55_values)

        # Construct the current state before saving either checkpoint.
        state = {
            'epoch': i,
            'model_state_dict': ddpm.state_dict(),
            'optimizer_state_dict': optim.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': loss.item(),
            'best_hd_prob': max(float(best_hd_prob), best_hd_prob_current.item()),
        }

        # Update and display best hotdog image
        if best_hd_prob_current > best_hd_prob:
            best_hd_prob = best_hd_prob_current.item()
            best_hd_image = xh[best_hd_prob_idx,:,:,:]

            with image_output:
                clear_output(wait=True)
                plt.figure(figsize=(8, 8))
                show(best_hd_image)
                plt.title(f'Best generated hot dog (confidence: {best_hd_prob:.3f})')
                display(plt.gcf())
                plt.close()
            print(f'Best generated hot dog (confidence: {best_hd_prob:.3f}) at epoch {i}')
            save_image(best_hd_image, sample_path/f'best_{i}_{best_hd_prob:.3f}.png')
            torch.save(state, best_model_path)

        torch.save(state, model_path)
