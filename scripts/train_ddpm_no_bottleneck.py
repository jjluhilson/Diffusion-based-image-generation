"""Train the no-bottleneck U-Net used by best-model-0_869.pth.

The downloaded checkpoint confirms 10,123,652 parameters, epoch 71, Adam with
initial lr=0.0032, and StepLR(step_size=40, gamma=0.25). The 250-epoch target
and gradient clipping follow the notebook; neither is recorded in the checkpoint.
Set load_checkpoint=True below to resume from the downloaded best checkpoint.
"""

# %% [markdown]
# <h1> Coursework 2: Generative Models </h1>
# 
# # Part 0 - Setup
# 
# ## Introduction
# 
# In this coursework, you will build a generative latent diffusion model from scratch. Initially, you'll learn to create robust embeddings using a VAE. However, due to resource limitations, creating high-quality embeddings this way will prove too costly. Instead, we will use a pre-existing image encoder-decoder model from the backbone of Stable Diffusion 2. Based on this, you will train a latent diffusion model (Denoising Diffusion Probabilistic Models - DDPM with pretrained VAE latent embeddings). We will generate new images from pure noise, without prompt conditioning or other frills.
# 
# Our goal is inspired by the famous hot-dog detector from the TV show Silicon Valley ([YouTube](https://www.youtube.com/watch?v=vIci3C4JkL0)), which turned out to be a more challenging machine learning problem than the show's creators might have anticipated. You will train a hot-dog generator using a clean and highly curated dataset. Afterwards, you'll test your model with a hot-dog detector we've provided to see if it can produce plausible hot-dog images.
# 
# Please manage your expectations regarding image quality. Two examples from our training runs are shown below. We are working with smaller image sizes and have optimized this task for the available GPU resources and limited training time. If done correctly, you should be able to generate images that somewhat resemble hot dogs after only a few hours of training. For context, current generative models like Stable Diffusion require many days of training on large clusters, which is beyond the scope of this course. Nevertheless, this exercise will also introduce you to the use of large-scale GPU resources and their operation from a developer's perspective on a cluster.
# 
# 
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/best_example.png" alt="Hot-dog Generator Model" width="200">
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/average_example.png" alt="Hot-dog Generator Model" width="200">
# 
# *Figure 1: One of the better Hot-dogs we managed to generate on small infrastructre (left) and an average result after 2h training (right).*
# 
# 
# ## Submission 
# Submissions will be done via LabTS (https://teaching.doc.ic.ac.uk/labts), similar to coursework 1. Please push your solution well in time and start early to avoid resource bottlenecks closer to the deadline. 
# 
# This notebook can be found in your gitlab LabTS generated gitlab repository. We also require you to clone our minimal base environment from https://github.com/bkainz/icl_dl_cw2_utils as automatically done when setting up the environment in code box 1. 
# 
# ## Training
# Training the VAE and DDPM will take quite a long time (some hours), please refer to the DoC GPU options detailed in the logistics lecture (https://www.doc.ic.ac.uk/~bkainz/teaching/DL/L01_logistics_lecture.pdf).
# 
# ## Testing
# TAs will run a testing cell (at the end of this notebook), so you are required to copy your data ```transform``` and ```denorm``` functions to a cell near the bottom of the document (it is demarkated). You are advised to check that your implementations pass these tests (in particular, the jit saving and loading may not work for certain niche functions). 
# 
# The VAE and the DDPM are separate parts so that you can manage your time. Each can yield 50% of the marks but they do not depend on each other for successful completion.
# 
# The DDPM will be tested with a hot-dog detector trained on https://universe.roboflow.com/workspace-2eqzv/hot-dog-detection/dataset/2 and https://www.kaggle.com/datasets/dansbecker/food-101. If one of your generated images is within the top-5 predicitons, save it and add to your repository. Your work is done at this point and if you implemented both parts correctly you will get 100% of the marks. 
# 
# ## General
# Feel free to add architectural alterations / custom functions outside of pre-defined code blocks. However, if you manipulate the model's inputs in some way, please include the same code in the TA test cell, so our tests will run easily.
# 
# The emphasis of both parts lies in understanding how the models behave and learn, however, some points will be available for getting good results with your LDM NOTE: you should not spend too long on this! Reasonable results are sufficent. It takes massive infrastructure and many GPU hours to train models like stable diffusion, so do NOT try to compete at this level here!

# %% [markdown]
# ## Setting up working environment
# You will need to install pytorch and import some utilities by running the following cell:

# %%
# %load_ext autoreload
# %autoreload 2

# # %%
# import importlib.util
# # Dictionary mapping package names to their pip install names
# packages = {
#     'torch': 'torch torchvision altair seaborn',
#     'accelerate': 'accelerate', 
#     'huggingface_hub': '--upgrade huggingface_hub',
#     'ipywidgets': 'ipywidgets',
#     'sklearn': 'scikit-learn',
#     'tqdm': 'tqdm',
#     'transformers': 'transformers',
#     'diffusers': 'diffusers[torch]',
#     'einops': 'einops'
# }

# # Check which packages are missing
# missing_packages = []
# for package, pip_name in packages.items():
#     if importlib.util.find_spec(package) is None:
#         missing_packages.append(pip_name)

# # Install all missing packages in a single pip call
# if len(missing_packages) > 0:
#     !pip install {' '.join(packages.values())}

# import os
# if not os.path.exists('icl_dl_cw2_utils'):
#     !git clone -q https://github.com/bkainz/icl_dl_cw2_utils


# %%
import tqdm
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, sampler

from icl_dl_cw2_utils.utils.hotdogdataset import DLHotDogDataset
from torchvision import transforms, datasets
from torchvision.utils import save_image, make_grid


# %%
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


# %% [markdown]
# Here we have some default pathing options which vary depending on the environment you are using. You can of course change these as you please.

# %%
# Initialization Cell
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

# %%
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

# %% [markdown]
# # Part 1 - Variational Autoencoder (50 points)

# %% [markdown]
#  ## Part 1.1 - Implementation and training (20 points)
#  
#  **Background:**
#  
#  Variational Autoencoders (VAEs) are generative models that learn to encode data into a lower-dimensional latent space and decode it back to reconstruct the original data. Unlike regular autoencoders, VAEs learn a probabilistic mapping by encoding inputs as distributions (typically Gaussian) in the latent space.
# 
#  The VAE architecture consists of:
#  - An encoder network that maps input x to parameters (μ, σ) of the latent distribution q(z|x)
#  - A sampling operation that draws latent vectors z from this distribution 
#  - A decoder network that reconstructs the input from z
# 
#  The loss function has two components:
#  - Reconstruction loss: How well the decoder reconstructs the input
#  - KL divergence loss: Ensures the latent distribution matches a prior p(z)
# 
#  **Your Task:**
#  
#  a. Implement a VAE with:
#  - A convolutional encoder network that outputs μ and σ for the latent distribution
#  - A sampling layer using the reparameterization trick
#  - A convolutional decoder network
#  - Appropriate hyperparameters (latent dimension, layer sizes etc.)
# 
#  More marks will be awarded for using convolutional layers vs. fully connected layers, as CNNs are better suited for image data.
#  
#  b. Implement the VAE loss function combining:
#  - Reconstruction loss (e.g. Binary Cross Entropy for MNIST)
#  - KL divergence between q(z|x) and p(z)
#  Then train the model and visualize results.
#  
#  You will first implement and train the VAE on the MNIST dataset of handwritten digits. After validating your implementation, you will extend it to work with a more complex dataset of hot dog images.
# 
#  The following sections will guide you through:
#  - Setting up the architecture
#  - Implementing the loss function  
#  - Training the model
#  - Analyzing the latent space
#  - Generating new samples
#  
#  ---

# %% [markdown]
# ### Part 1.1a - Implement VAE (10 Points)
# 
# #### Hyper-parameter selection

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# Necessary Hyperparameters 
# num_epochs = 50
# learning_rate = 0.0028 #0.03
# batch_size = 128
# latent_dim = 32 # Choose a value for the size of the latent space

# # Additional Hyperparameters 
# # beta = 1
# num_annealing_epochs = 10
# lr_gamma = 0.5
# lr_step_size = 50

# # Mean and std of the training data
# mean = 0.1307
# std = 0.3081

# # (Optionally) Modify transformations on input
# transform = transforms.Compose([
#     transforms.ToTensor(),
#     # Don't normalise since we will use the Binary Cross-Entropy loss
#     # as the data is nearly binary (see histogram plot in "Defining a Loss" section)
#     #transforms.Normalize(mean, std),

#     # We could add some data augmentation here (eg random rotations)
#     # but to keep it simple we won't
# ])

# # (Optionally) Modify the network's output for visualizing your images
# def denorm(x):
#     #transforms.Normalize(-mean/std, 1/std)
#     return x

# # %% [markdown]
# # #### Data loading

# # %%
# train_dat = datasets.MNIST(
#     data_path, train=True, download=True, transform=transform
# )
# test_dat = datasets.MNIST(data_path, train=False, transform=transform)

# loader_train = DataLoader(train_dat, batch_size, shuffle=True)
# loader_test = DataLoader(test_dat, batch_size, shuffle=False)

# # Don't change 
# sample_inputs, _ = next(iter(loader_test))
# fixed_input = sample_inputs[:32, :, :, :]
# save_image(fixed_input, content_path/'results/vae/image_original.png')



# # %% [markdown]
# #  #### Model Definition
# #  
# #  <figure>
# #    <img src="https://blog.bayeslabs.co/assets/img/vae-gaussian.png" style="width:60%">
# #    <figcaption>
# #      Fig.1 - VAE Diagram (with a Guassian prior), taken from <a href="https://blog.bayeslabs.co/2019/06/04/All-you-need-to-know-about-Vae.html">1</a>.
# #    </figcaption>
# #  </figure>
# #  
# #  A Variational Autoencoder (VAE) consists of several key components:
# #  * Encoder: Compresses input data into a lower dimensional latent space
# #  * Reparametrization: Samples from the latent distribution in a differentiable way
# #  * Decoder: Reconstructs the original input from the latent representation
# # 
# #  You will need to define:
# #  * The hyperparameters - Control model capacity and training behavior
# #  * The constructor - Initialize model architecture and layers
# #  * encode - Maps input to mean and log variance of latent distribution
# #  * reparametrize - Samples latent vectors using reparametrization trick
# #  * decode - Maps latent vectors back to input space
# #  * forward - Combines all components into full forward pass
# #  
# #  Requirements:
# #  * This model MUST NOT have more than 1M parameters
# #  
# #  Hints:
# #  - It is common practice to encode the log of the variance, rather than the variance
# #    (This improves numerical stability during training)
# #  - You might try using BatchNorm
# #    (This can help stabilize training and reduce internal covariate shift)

# # %%
# # *CODE FOR PART 1.1a IN THIS CELL*

# # Define any deep CNN/MLP network class here if needed
# ...

# class VAE(nn.Module):                    
#     def __init__(self, channels, latent_dim):
#         super(VAE, self).__init__()
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         self.latent_dim = latent_dim
        
#         # Encoder layers
#         self.encoder = nn.Sequential(
#             nn.Conv2d(channels, 32, kernel_size=4, stride=2, padding=1),
#             nn.BatchNorm2d(32),
#             nn.LeakyReLU(negative_slope=0.1),
#             nn.Dropout2d(p=0.2),
    
#             nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
#             nn.BatchNorm2d(64),
#             nn.LeakyReLU(negative_slope=0.1),
#             nn.Dropout2d(p=0.2),
    
#             nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm2d(128),
#             nn.LeakyReLU(negative_slope=0.1),
#             nn.Dropout2d(p=0.2)
#         )
        
#         # Fully connected layers for mean and log variance
#         # self.fc_mu = nn.Linear(256 * 1 * 1, latent_dim)
#         # self.fc_logvar = nn.Linear(256 * 1 * 1, latent_dim)
#         self.fc_mu = nn.Linear(128 * 7 * 7, latent_dim)
#         self.fc_logvar = nn.Linear(128 * 7 * 7, latent_dim)
        
#         # Decoder layers
#         # self.decoder_fc = nn.Linear(latent_dim, 256 * 1 * 1)
#         self.decoder_fc = nn.Linear(latent_dim, 128 * 7 * 7)
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm2d(64),
#             nn.LeakyReLU(negative_slope=0.1),
#             nn.Dropout2d(p=0.2),
            
#             nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
#             nn.BatchNorm2d(32),
#             nn.LeakyReLU(negative_slope=0.1),
#             nn.Dropout2d(p=0.2),
            
#             nn.ConvTranspose2d(32, channels, kernel_size=4, stride=2, padding=1),
#             nn.Sigmoid()
#         )
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
    
#     # We provide with a helper function in case it is useful
#     # def make_layer_encode(self, block, in_channel, out_channel, stride, num_blocks, expand_ratio):
#     #     layers = []
#     #     for i in range(num_blocks):
#     #         if i == 1:
#     #             s = stride
#     #         else:
#     #             s = 1
#     #         layers.append(block(in_channel, out_channel, s, expand_ratio))
#     #         in_channel = out_channel
#     #     return nn.Sequential(*layers)    

#     def encode(self, x):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         # print(x.shape)
#         h = self.encoder(x)
#         # print(h.shape)
#         h = h.view(h.size(0), -1)  # Flatten the tensor
#         mu = self.fc_mu(h)
#         logvar = self.fc_logvar(h)
#         return mu, logvar
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
    
#     def reparametrize(self, mu, logvar):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         std = torch.exp(0.5 * logvar)
#         eps = torch.randn_like(std)
#         z = mu + eps * std
#         return z
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 

#     def decode(self, z):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         h = self.decoder_fc(z)
#         h = h.view(h.size(0), 128, 7, 7)  # Reshape to match the decoder input
#         return self.decoder(h)
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
#         # return z
    
#     def forward(self, x):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         mu, logvar = self.encode(x)
#         z = self.reparametrize(mu, logvar)
#         out = self.decode(z)
#         # print(out.shape)
        
#         if torch.isnan(out).any() or torch.isinf(out).any():
#             return None
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
#         return out, mu, logvar

# model = VAE(1, latent_dim).to(device)
# params = sum(p.numel() for p in model.parameters() if p.requires_grad)
# print("Total number of parameters is: {}".format(params))
# print(model)
# # optimizer
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# # %%
# import otter
# grader=otter.Notebook("dl_cw2.ipynb")
# grader.check("Q1.1a Implement VAE")

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # ---

# # %% [markdown]
# # ### Part 1.1b - Training the Model (5 Points)
# # 
# # #### Defining a Loss
# # Recall the Beta VAE loss, with an encoder $q$ and decoder $p$:
# # $$ \mathcal{L}=\mathbb{E}_{q_\phi(z \mid X)}[\log p_\theta(X \mid z)]-\beta D_{K L}[q_\phi(z \mid X) \| p_\theta(z)]$$
# # 
# # In order to implement this loss you will need to think carefully about your model's outputs and the choice of prior.
# # 
# # There are multiple accepted solutions. Explain your design choices based on the assumptions you make regarding the distribution of your data.
# # 
# # * Hint: this refers to the log likelihood as mentioned in the tutorial. Make sure these assumptions reflect on the values of your input data, i.e. depending on your choice you might need to do a simple preprocessing step.
# # 
# # * You are encouraged to experiment with the weighting coefficient $\beta$ and observe how it affects your training
# # 
# # * This will take between 5-20 min training time for 15 epochs.

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # *CODE FOR PART 1.1b IN THIS CELL*

# def loss_function_VAE(recon_x, x, mu, logvar, beta):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
    
#         # Reconstruction loss (Negative Log-Likelihood, NLL)
#         # For binary data (e.g., MNIST), use binary cross-entropy
#         # print("HI")
#         NLL = F.binary_cross_entropy(recon_x, x, reduction='sum')
        
#         # print("NLL: ", NLL)
        
#         # For continuous data, use mean squared error
#         # NLL = F.mse_loss(recon_x, x, reduction='sum')
        
#         # KL Divergence (KLD)
#         # KL divergence between q(z|x) and p(z) = N(0, I)
#         KLD = -0.5 * beta * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#         # print("KLD: ", KLD)
        
#         # Total loss (beta-VAE formulation)
#         # total_loss = NLL + beta * KLD
        
#         return NLL + KLD, NLL, KLD

#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 

# model = VAE(1, latent_dim).to(device)
# model_path = content_path / f"checkpoints/vae/VAE_model_{latent_dim}.pth"

#  #optional -- do this if you want to continue training on a previous training run
# load_checkpoint = False
# if os.path.exists(model_path) and load_checkpoint:
#     print("loading existing model...")
#     model.load_state_dict(torch.load(model_path))


# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# train_losses = []
# test_losses = []
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = lr_step_size, gamma = lr_gamma)

# # num_epochs = 10 #! For testing
# for epoch in range(num_epochs):     
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
       
#         total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
#         model.train()
#         beta = 5 * min(1.0, epoch / num_annealing_epochs)
#         # beta = 2
#         for data, y in loader_train:
#             # Move data to the device (e.g., GPU)
#             data = data.to(device)
        
#             # Zero the gradients
#             optimizer.zero_grad()
            
#             # Forward pass
#             # print(data.shape)
#             recon_x, mu, logvar = model(data)
#             if torch.isnan(recon_x).any() or torch.isinf(recon_x).any():
#                 print("NaN or Inf values detected in the reconstructed tensor!")
#                 recon_x = None
#                 exit
#                 break
#             # print(recon_x.shape)
            
#             # Compute loss
#             if torch.isnan(data).any() or torch.isinf(data).any():
#                 print("NaN or Inf values detected in the input tensor!")
#             loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
            
#             # Backward pass and optimization
#             loss.backward()
#             optimizer.step()
            
#             # Accumulate losses
#             total_loss += loss.item()
#             total_NLL_loss += NLL.item()
#             total_KLD_loss += KLD.item()
            
#         train_losses.append([total_loss / len(loader_train.dataset), total_NLL_loss / len(loader_train.dataset), total_KLD_loss / len(loader_train.dataset)])

#         total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
#         model.eval()
#         with torch.no_grad():
#             for data, y in loader_test:
#                 # Move data to the device
#                 data = data.to(device)
                
#                 # Forward pass
#                 recon_x, mu, logvar = model(data)
                
#                 # Compute loss
#                 loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
                
#                 # Accumulate losses
#                 total_loss += loss.item()
#                 total_NLL_loss += NLL.item()
#                 total_KLD_loss += KLD.item()
#         test_losses.append([total_loss / len(loader_test.dataset), total_NLL_loss / len(loader_test.dataset), total_KLD_loss / len(loader_test.dataset)])
#         lr = optimizer.param_groups[0]['lr']
#         print(f'Epoch: {epoch}, train loss = {train_losses[-1][0]:.2f}, train NLL loss = {train_losses[-1][1]:.2f}, train KLD loss = {train_losses[-1][2]:.2f}, test loss = {test_losses[-1][0]:.2f}, lr = {lr:.5f}')

#         scheduler.step()

#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
#         # save the model
#         if epoch % 5 == 0:
#             with torch.no_grad():
#                 torch.save(model.state_dict(), model_path)
                
#         if epoch == num_epochs - 1:
#             with torch.no_grad():
#                 torch.jit.save(torch.jit.trace(model, (data), check_trace=False),
#                     str(content_path/'checkpoints/vae/VAE_model_jit.pth'))

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # ### Part 1.1c - Data Exploration and choice of loss (5 Points)
# # 
# # The data distribution is very important when deciding which loss to implement for the decoder $p(x|z)$. Compute the following:
# # 
# # * Histogram of the input data domain.
# # * Reconstruction loss assuming $p(x|z)$ is Gaussian distributed.
# # * Reconstruction loss assuming $p(x|z)$ is Bernoulli distributed.
# # 
# # Reflect on your implementation and make any necessary changes to your final model (choice loss function and decoder activation functions) by looking at the histogram.
# # 

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# model = VAE(1, latent_dim).to(device)  # Replace MyModelClass with your model class
# model.load_state_dict(torch.load(content_path/'checkpoints/vae/VAE_model_32.pth'))

# # %%
# # Any code for your explanation here

# import math
# import matplotlib.pyplot as plt

# #######################################################################
# #                       ** START OF YOUR CODE **
# #######################################################################
        
# # Set-up
# x, _ = next(iter(loader_test))
# x = x.to(device)[0:32, :, :, :]

# recon_x = model(x)[0]

# # print(x.shape)
# # print(recon_x.shape)

# # Gaussian distribution
# mse = F.mse_loss(recon_x, x, reduction='sum')  # Sum over all pixels and samples
# constant_terms = 0.5 * x.numel() * torch.log(2 * torch.tensor(torch.pi))  # Constant terms
# log_prob = 0.5 * mse + constant_terms  # Negative log-likelihood

# multinoulli_cross_entropy = F.cross_entropy(recon_x, x.argmax(dim=1), reduction='sum')  # Sum over all pixel

# # print(x)
# # print(recon_x)

# loss1 = log_prob
# loss2 = mse
# loss3 = log_prob

# loss4 = multinoulli_cross_entropy

# binary_cross_entropy = F.binary_cross_entropy(recon_x, x, reduction='sum')  # Sum over all pixel

# loss5 = binary_cross_entropy

# print('Gaussian distribution')
# print(f'Normal log prob:                 {loss1:.3f}')
# print(f'MSE:                             {loss2:.3f}')
# print(f'MSE + constant terms = log prob: {loss3:.3f}')
# print()
# print('Multinulli distribution')
# print(f'Cross entropy:              {loss4:.3f}')
# print('Bernoulli distribution')
# print(f'Bernoulli log prob:              {loss4:.3f}')
# print(f'BCE:                             {loss5:.3f}')

# all_train_dataloader = DataLoader(train_dat, len(train_dat))
# data = next(iter(all_train_dataloader))
# data = data[0].flatten().numpy()
# plt.hist(data, bins=100)
# plt.grid()
# plt.title('Histogram of the training data\nshowing nearly binomial distribution')

# #######################################################################
# #                       ** END OF YOUR CODE **
# ####################################################################### 

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # ## Part 1.2 - Evaluation (10 points)
# # 
# # a. Plot your loss curves
# # 
# # b. Show reconstructions and samples
# # 
# # ### Part 1.2a - Loss Curves (3 Points)
# # Plot your loss curves (6 in total, 3 for the training set and 3 for the test set): total loss, reconstruction log likelihood loss, KL loss (x-axis: epochs, y-axis: loss). If you experimented with different values of $\beta$, you may wish to display multiple plots (worth 1 point).

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # *CODE FOR PART 1.2a IN THIS CELL*
# #######################################################################
# #                       ** START OF YOUR CODE **
# #######################################################################
# import matplotlib.pyplot as plt

# fig, ax = plt.subplots()
# train_losses_ = np.array(train_losses)
# test_losses_ = np.array(test_losses)

# epochs = np.arange(train_losses_.shape[0])

# train_l = [train_losses_[:, 0], train_losses_[:, 1], train_losses_[:, 2]] # Extract the losses by type
# test_l = [test_losses_[:, 0], test_losses_[:, 1], test_losses_[:, 2]] # Extract the losses by type
# labels = ['total', 'NLL', 'KL']
# colors = ['blue', 'orange', 'green'] # Assign colors to each loss type

# for i in range(3):  # Iterate through the loss types
#     ax.plot(epochs, train_l[i], label=f'Train {labels[i]}', color=colors[i])
#     ax.plot(epochs, test_l[i], label=f'Test {labels[i]}', linestyle='--', color=colors[i]) # Use dashed lines for test loss

# ax.grid()
# ax.legend()
# ax.set_xlabel('Epochs')
# ax.set_ylabel('Loss')
# ax.set_title('Loss curves for beta = 5, latent vectors = 20')
# #######################################################################
# #                       ** END OF YOUR CODE **
# ####################################################################### 

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # ### Part 1.2b - Samples and Reconstructions (7 Points)
# # Visualize a subset of the images of the test set and their reconstructions **as well as** a few generated samples. Most of the code for this part is provided. You only need to call the forward pass of the model for the given inputs (might vary depending on your implementation). (4 points)
# # 
# # For reference, here's [some samples from our VAE](https://imgur.com/NwNMuG3).
# # 

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # *CODE FOR PART 1.2b IN THIS CELL*

# # load the model
# print('Input images')
# print('-'*50)

# sample_inputs, _ = next(iter(loader_test))
# fixed_input = sample_inputs[0:32, :, :, :]
# # visualize the original images of the last batch of the test set
# img = make_grid(denorm(fixed_input), nrow=8, padding=2, normalize=False,
#                 scale_each=False, pad_value=0)
# plt.figure()
# show(img)

# print('Reconstructed images')
# print('-'*50)
# model.eval()
# with torch.no_grad():
#     # visualize the reconstructed images of the last batch of test set
    
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     #######################################################################
#     recon_batch = model(sample_inputs.to(device)[0:32, :, :, :])[0]
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     ####################################################################### 
    
#     recon_batch = recon_batch.cpu()
#     recon_batch = make_grid(denorm(recon_batch), nrow=8, padding=2, normalize=False,
#                              scale_each=False, pad_value=0)
#     plt.figure()
#     show(recon_batch)

# print('Generated Images')  
# print('-'*50)
# model.eval()
# n_samples = 256
# z = torch.randn(n_samples,latent_dim).to(device)
# with torch.no_grad():
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     #######################################################################
#     samples = model.decode(z.to(device))
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     ####################################################################### 
    
#     samples = samples.cpu()
#     samples = make_grid(denorm(samples), nrow=16, padding=2, normalize=False,
#                              scale_each=False, pad_value=0)
#     plt.figure(figsize = (8,8))
#     show(samples)

# # %% [markdown]
# # ### Discussion
# # Provide a brief analysis of your loss curves and reconstructions: 
# # * What do you observe in the behaviour of the log-likelihood loss and the KL loss (increasing/decreasing)?
# # * Can you intuitively explain if this behaviour is desirable? 
# # * What is posterior collapse and did you observe it during training (i.e. when the KL is too small during the early stages of training)? 
# #     * If yes, how did you mitigate it? How did this phenomenon reflect on your output samples?
# #     * If no, why do you think that is?

# # %% [markdown]
# # ### Your Answer (3 points)

# # %% [markdown]
# # I did observe this. Initially I set beta to be quite large. When this was the case, the NLL loss was essentially ignored, and instead the KL divergence loss was 0 while the reconstruction loss was very high.  
# # 
# # To mitigate this I set beta to be very low, and then I observed fantastic reconstruction results, but the KL divergence term remained high throughout.  
# # 
# # To find a good balance, I utilised KL annealing where the value of beta increases with the number of epochs, until it reaches its final value of 1. The value of beta does not exceed this to prevent posterior collapse from re-occuring.

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # 
# # ## Part 1.3 - Latent Space Exploration (10 points)
# # 
# # In this question you are asked to qualitatively assess the learned representations that your model has learned. In particular:
# # 
# # a. Dimensionality Reduction of learned embeddings
# # 
# # b. Interpolating in the latent space
# # 
# # ### Part 1.3a - T-SNE on Embeddings (5 Points)
# # Extract the latent representations of the test set and visualize them using [T-SNE](https://en.wikipedia.org/wiki/T-distributed_stochastic_neighbor_embedding)  [(see implementation)](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html). You can use a T-SNE implementation from a library such as scikit-learn. 
# # 
# # You are encouraged to also produce a matplotlib plot (please use different colours for each digit class) with different (max 4) perplexity values (e.g. 3, 30, 50).

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # *CODE FOR PART 1.3a IN THIS CELL
# #######################################################################
# #                       ** START OF YOUR CODE **
# #######################################################################
# from sklearn.manifold import TSNE

# #! You can vary the size of the test set for quick debugging. We recommend 1000 to 10000 to final tests
# test_dataloader = DataLoader(test_dat, 10000, shuffle=False)

# # Get latent dimensions for test set
# z_list = []
# labels_list = []
# with torch.no_grad():  # Important: No gradients needed for inference
#     for images, labels in test_dataloader:
#         mu, logvar = model.encode(images.to(device))
#         z = model.reparametrize(mu, logvar)
#         z_list.append(z.cpu().numpy()) # move to cpu and convert to numpy
#         labels_list.append(labels.cpu().numpy())

# z = np.concatenate(z_list) # concatenate the list of z's into one numpy array
# y = np.concatenate(labels_list) # concatenate the list of labels into one numpy array
# # z = np.concatenate(z)
# # y = np.concatenate(y)


# # Perform TSNE
# print('Performing TSNE')

# # Different perplexities
# perplexities = [5, 30, 50]
# z_embedded = []

# for perplexity in perplexities:
#     tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42) # Set random_state for reproducibility
#     z_embedded.append(tsne.fit_transform(z))


# z_embedded_5 = z_embedded[0]
# z_embedded_30 = z_embedded[1]
# z_embedded_50 = z_embedded[2]
# #######################################################################
# #                       ** END OF YOUR CODE **
# ####################################################################### 

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# # 

# # %%
# fig, ax = plt.subplots(1, 3, figsize=(19.2, 4.8))
# labels = [5, 30, 50]
# z_list = [z_embedded_5, z_embedded_30, z_embedded_50]
# for i in range(len(labels)):
#     for digit in np.unique(y):
#         idx = np.where(y == digit)
#         ax[i].scatter(z_list[i][idx,0], z_list[i][idx,1], label=digit)
#     ax[i].legend()
#     ax[i].set_title(f'TSNE plot for beta = 5, latent vectors = 20, perplexity = {labels[i]}')

# # %% [markdown]
# # ### Part 1.3b - Interpolating in $z$ (5 Points)
# # 
# # Perform a linear interpolation in the latent space of the autoencoder by choosing any two digits from the test set. What do you observe regarding the transition from on digit to the other?
# # 

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # CODE FOR PART 1.3b IN THIS CELL
# #######################################################################
# #                       ** START OF YOUR CODE **
# #######################################################################
# num_steps = 10

# sample_inputs, _ = next(iter(loader_test))
# # Generate 2 random indices
# random_indices = torch.randint(0, batch_size, (2,))
# # Select the images at those indices
# random_inputs = sample_inputs[random_indices]

# image1 = random_inputs[0]
# image2 = random_inputs[1]
# image1 = image1.unsqueeze(0) # Add batch dimension
# image2 = image2.unsqueeze(0) # Add batch dimension

# # Encode the images
# with torch.no_grad():
#     mu1, logvar1 = model.encode(image1.to(device))
#     mu2, logvar2 = model.encode(image2.to(device))
    

# # Linear interpolation in latent space
# interpolated_embeddings = []
# for alpha in torch.linspace(0, 1, num_steps):
#     int_mu = (1 - alpha) * mu1 + alpha * mu2
#     int_logvar = (1 - alpha) * logvar1 + alpha * logvar2
#     int_z = model.reparametrize(int_mu, int_logvar)
#     interpolated_embeddings.append(int_z)
# interpolated_embeddings = torch.stack(interpolated_embeddings)

# with torch.no_grad():
#     interpolated_images = model.decode(interpolated_embeddings.to(device))

# def imshow(img, ax):
#     img = img.permute(1, 2, 0)
#     ax.imshow(img.cpu().numpy())
#     ax.axis('off')

# fig, axes = plt.subplots(1, interpolated_images.size(0) + 2, figsize=(20, 5))
# imshow(image1[0], axes[0])
# axes[0].set_title('Original Image 1')
# for i in range(interpolated_images.size(0)):
#     imshow(interpolated_images[i], axes[i + 1])
# axes[1].set_title('Interpolated Images')
# imshow(image2[0], axes[-1])
# axes[-1].set_title('Original Image 2')
# plt.show()
# #######################################################################
# #                       ** END OF YOUR CODE **
# ####################################################################### 

# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# #  ## Part 1.4 - Hot Dog Generation (10 points)
# # 
# #  Now we'll apply our VAE to the more challenging task of generating hot dog images. This requires adapting our model to handle:
# # 
# #  - RGB images (3 channels instead of 1)
# # 
# #  - More complex visual features
# # 
# #  - Higher resolution inputs
# # 

# # %%
# # %%
# # Now let's adapt our VAE for hot dog image generation
# # The DLHotDogDataset class will automatically download and prepare the dataset
# # Since our VAE architecture is relatively simple, we'll start with the same 
# # resolution as MNIST (28x28) to establish a baseline
# # Note this can take a while to load

# # Define image parameters
# image_size = 28  # Same size as MNIST for initial experiments
# batch_size = 64  # Process 64 images at a time

# # Define training data transforms
# # - ToTensor: Convert PIL images to tensors and scale to [0,1]
# # - Normalize: Rescale to [-1,1] using mean=(0.5,0.5,0.5) and std=(0.5,0.5,0.5)
# # - Resize: Scale images to 28x28
# # - Random flips: Data augmentation to help prevent overfitting
# transform_ = transforms.Compose(
#     [transforms.ToTensor(),
#      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
#      transforms.Resize((image_size, image_size)),
#      transforms.RandomHorizontalFlip(p=0.5),
#      transforms.RandomVerticalFlip(p=0.5)]
#      )

# # Define test data transforms - same as training but without augmentation
# transform_test = transforms.Compose([
#     transforms.ToTensor(),
#      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
#     transforms.Resize((image_size, image_size))
# ])

# # Create train and test datasets
# hotdogdata_train = DLHotDogDataset(root=data_path, transform=transform_, split='train')
# hotdogdata_test = DLHotDogDataset(root=data_path, transform=transform_test, split='test')

# # Create data loaders for batched processing
# # Shuffle training data but keep test data ordered
# hotdogdata_loader_train = DataLoader(hotdogdata_train, batch_size, shuffle=True)
# hotdogdata_loader_test = DataLoader(hotdogdata_test, batch_size, shuffle=False)

# # Save a batch of original test images for later comparison
# # Takes first 32 images from test set
# sample_inputs_, _ = next(iter(hotdogdata_loader_test))
# fixed_input_ = sample_inputs_[:32, :, :, :]
# save_image(fixed_input_, content_path/'results/vae/image_original_hd.png')

# # %% [markdown]
# #  #### Part 1.4a - Train the VAE (4 points)
# # 
# # 
# # 
# #  * here you will need to assume a normal distribution for your loss function unlike above
# # 
# #  * the data also has 3 channels now instead of only one
# # 
# #  * otherwise the VAE can be trained in the same way as for MNIST above
# # 
# #  * training will take 60 min for this dataset for 30 epochs (more samples) but results will be limited as shown in Fig 3. (except if your VAE is brilliant ;) ).
# # 
# # 
# # 
# # 

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # %%
# #We need a bit more training as for MNIST but don't expect much
# num_epochs = 60

# def loss_function_VAE(recon_x, x, mu, logvar, beta):
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################  
#         # Assume Normal distribution
#         NLL = F.mse_loss(recon_x, x, reduction='sum')
#         KLD = -0.5 * beta * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
#         return NLL + KLD, NLL, KLD

#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 

# model = VAE(3, latent_dim).to(device)
# model_path = content_path / f"checkpoints/vae/VAE_hd_model_{latent_dim}.pth"

#  #optional -- do this if you want to continue training on a previous training run
# load_checkpoint = False
# if os.path.exists(model_path) and load_checkpoint:
#     print("loading existing model...")
#     model.load_state_dict(torch.load(model_path))
    
# optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# train_losses = []
# test_losses = []
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = lr_step_size, gamma = lr_gamma)
# for epoch in range(num_epochs):     
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
#         model.train()
#         beta = min(1.0, epoch / num_annealing_epochs)
#         for data, y in hotdogdata_loader_train:
#             # Move data to the device (e.g., GPU)
#             data = data.to(device)
        
#             # Zero the gradients
#             optimizer.zero_grad()
            
#             # Forward pass
#             # print(data.shape)
#             recon_x, mu, logvar = model(data)
#             if torch.isnan(recon_x).any() or torch.isinf(recon_x).any():
#                 print("NaN or Inf values detected in the reconstructed tensor!")
#                 recon_x = None
#                 exit
#                 break
#             # print(recon_x.shape)
            
#             # Compute loss
#             if torch.isnan(data).any() or torch.isinf(data).any():
#                 print("NaN or Inf values detected in the input tensor!")
#             loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
            
#             # Backward pass and optimization
#             loss.backward()
#             optimizer.step()
            
#             # Accumulate losses
#             total_loss += loss.item()
#             total_NLL_loss += NLL.item()
#             total_KLD_loss += KLD.item()
            
#         train_losses.append([total_loss / len(hotdogdata_loader_train.dataset), total_NLL_loss / len(hotdogdata_loader_train.dataset), total_KLD_loss / len(hotdogdata_loader_train.dataset)])

#         total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
#         model.eval()
#         with torch.no_grad():
#             for data, y in hotdogdata_loader_test:
#                 # Move data to the device
#                 data = data.to(device)
                
#                 # Forward pass
#                 recon_x, mu, logvar = model(data)
                
#                 # Compute loss
#                 loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
                
#                 # Accumulate losses
#                 total_loss += loss.item()
#                 total_NLL_loss += NLL.item()
#                 total_KLD_loss += KLD.item()
#         test_losses.append([total_loss / len(hotdogdata_loader_test.dataset), total_NLL_loss / len(hotdogdata_loader_test.dataset), total_KLD_loss / len(hotdogdata_loader_test.dataset)])
#         lr = optimizer.param_groups[0]['lr']
#         print(f'Epoch: {epoch}, train loss = {train_losses[-1][0]:.2f}, train NLL loss = {train_losses[-1][1]:.2f}, train KLD loss = {train_losses[-1][2]:.2f}, test loss = {test_losses[-1][0]:.2f}, lr = {lr:.5f}')

#         scheduler.step()

#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         ####################################################################### 
#         # save the model
#         if epoch % 5 == 0:
#             with torch.no_grad():
#                 torch.save(model.state_dict(), model_path)
                
#         if epoch == num_epochs - 1:
#             with torch.no_grad():
#                 torch.jit.save(torch.jit.trace(model, (data), check_trace=False),
#                     str(content_path/'checkpoints/vae/VAE_hd_model_jit.pth'))


# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# #  #### Part 1.4b - Sample Visualisation (3 points)
# # 
# # 
# # 
# #  <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/bad_VAE.png" alt="Hot-dog Generator Model" width="100">
# # 
# # 
# # 
# #  *Figure 3: do not expect samples getting much better than this.*

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # %%
# # *CODE FOR PART 1.2b IN THIS CELL*

# # load the model
# print('Input images')
# print('-'*50)

# sample_inputs, _ = next(iter(hotdogdata_loader_test))
# fixed_input = sample_inputs[0:32, :, :, :]
# # visualize the original images of the last batch of the test set
# img = make_grid(denorm(fixed_input), nrow=8, padding=2, normalize=False,
#                 scale_each=False, pad_value=0)
# plt.figure()
# show(img)

# print('Reconstructed images')
# print('-'*50)
# model.eval()
# with torch.no_grad():
#     # visualize the reconstructed images of the last batch of test set
    
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     #######################################################################
#     recon_batch = model(sample_inputs.to(device)[0:32, :, :, :])[0]
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     ####################################################################### 
    
#     recon_batch = recon_batch.cpu()
#     recon_batch = make_grid(denorm(recon_batch), nrow=8, padding=2, normalize=False,
#                             scale_each=False, pad_value=0)
#     plt.figure()
#     show(recon_batch)

# print('Generated Images')  
# print('-'*50)
# model.eval()
# n_samples = 256
# z = torch.randn(n_samples,latent_dim).to(device)
# with torch.no_grad():
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     #######################################################################
#     samples = model.decode(z.to(device))
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     ####################################################################### 
    
#     samples = samples.cpu()
#     samples = make_grid(denorm(samples), nrow=16, padding=2, normalize=False,
#                             scale_each=False, pad_value=0)
#     plt.figure(figsize = (8,8))
#     show(samples)


# # %% [markdown]
# # <!-- END QUESTION -->
# # 
# #  #### Part 1.4c - Interpolating in $z$ (3 points)
# # 
# # 
# # 
# #  Perform a linear interpolation in the latent space of the autoencoder by choosing any two digits from the test set. What do you observe regarding the transition from on digit to the other?

# # %% [markdown]
# # <!-- BEGIN QUESTION -->
# # 
# # 

# # %%
# # %%
# # CODE FOR PART 1.3b IN THIS CELL
# #######################################################################
# #                       ** START OF YOUR CODE **
# #######################################################################
# num_steps = 10

# sample_inputs, _ = next(iter(hotdogdata_loader_test))
# # Generate 2 random indices
# random_indices = torch.randint(0, batch_size, (2,))
# # Select the images at those indices
# random_inputs = sample_inputs[random_indices]

# image1 = random_inputs[0]
# image2 = random_inputs[1]
# image1 = image1.unsqueeze(0) # Add batch dimension
# image2 = image2.unsqueeze(0) # Add batch dimension

# # Encode the images
# with torch.no_grad():
#     mu1, logvar1 = model.encode(image1.to(device))
#     mu2, logvar2 = model.encode(image2.to(device))
    

# # Linear interpolation in latent space
# interpolated_embeddings = []
# for alpha in torch.linspace(0, 1, num_steps):
#     int_mu = (1 - alpha) * mu1 + alpha * mu2
#     int_logvar = (1 - alpha) * logvar1 + alpha * logvar2
#     int_z = model.reparametrize(int_mu, int_logvar)
#     interpolated_embeddings.append(int_z)
# interpolated_embeddings = torch.stack(interpolated_embeddings)

# with torch.no_grad():
#     interpolated_images = model.decode(interpolated_embeddings.to(device))


# def imshow(img, ax):
#     img = img.permute(1, 2, 0)
#     ax.imshow(img.cpu().numpy())
#     ax.axis('off')

# fig, axes = plt.subplots(1, interpolated_images.size(0) + 2, figsize=(20, 5))
# imshow(image1[0], axes[0])
# axes[0].set_title('Original Image 1')
# for i in range(interpolated_images.size(0)):
#     imshow(interpolated_images[i], axes[i + 1])
# axes[1].set_title('Interpolated Images')
# imshow(image2[0], axes[-1])
# axes[-1].set_title('Original Image 2')
# plt.show()
#######################################################################
#                       ** END OF YOUR CODE **
####################################################################### 


# %% [markdown]
# <!-- END QUESTION -->
# 
#  <h3> oh boy, this looks terribe... </h3>
# 
# 
# 
#  let's use a more powerful pretrained VAE in Part 2.

# %% [markdown]
# ----

# %% [markdown]
# # Part 2 - Denoising Diffusion Probabilistic Model (DDPM) (50 Points)

# %% [markdown]
# Since the VAE above is undertrained to represent hot dogs well, we try to use one of the most powerful representation embeddings to date, the VAE of Stable Diffusion. This we can get from HuggingFace. If the provided token does not work, get a huggingface.com account and generate your own access token. This is required to download the model. 

# %%
import os 
# We specified data path in part 1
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

# %% [markdown]
# <h2> Loading a pretrained VAE from HuggingFace </h2>
#  Let's do what many generative AI researchers do right now and connect to HuggingFace's transformer library and model zoo.
#  This will give us access to powerful pretrained models like Stable Diffusion's VAE.
# 
#  To access the pretrained models from HuggingFace, we need a write access token.
#  This token acts like a password that gives us permission to download models from HuggingFace's model hub.
#  
#  When you run the cell below, you'll be prompted to login to HuggingFace if you don't have a token.
#  After logging in, make sure to select "Write" access when generating your token, as shown in the screenshot.
#  The write access token will allow us to not only read but also potentially contribute models back to the community.
#  
#  <img src="https://www.doc.ic.ac.uk/~afs219/hf_token_example.png" width="450"/>

# %%
from huggingface_hub import login, HfFolder

# Get token from environment variable or prompt user to login
# ***REMOVED***
manual_token = "***REMOVED***"
if manual_token is None:
    token = HfFolder.get_token()
    if token is None:
        print("Please login to Hugging Face to get a token")
        login(add_to_git_credential=True)
else:
    token = manual_token
    login(token=token, add_to_git_credential=True)

# %% [markdown]
# The following provides a simple wrapper for Stable Diffusion's extensively trained VAE

# %%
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
            #x = self.vae.decode(z , return_dict=False)[0]

        x = ((1 + x) * 0.5).clip(0, 1)
        return x

sd_vae = VAE()


# %% [markdown]
#  ## Part 2.1 - Exploring the Stable Diffusion VAE (3 points)
#  
#  Now that we have access to a pretrained VAE from Stable Diffusion, let's explore its capabilities and compare its performance to our trained VAE from Part 1. We'll perform similar experiments to analyze the quality and characteristics of its latent space:
# 
#  1. Linear interpolation between embeddings to examine the smoothness and meaningfulness of the latent space transitions
#  2. Random sampling from the latent space to assess the quality of the generated images and understand what the VAE has learned
# 
#  This comparison will help us understand how a production-grade VAE performs compared to our simpler implementation which was trained on a small dataset.
# 

# %%
# Configure autoreload to automatically reload modules when they change
# %load_ext autoreload
# %autoreload 2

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

# Create data loaders for efficient batching
# num_workers=8 enables parallel data loading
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


# %% [markdown]
# ### Part 2.1a - Interpolating in $z$ (1 point)
# 
# Perform a linear interpolation in the latent space of the autoencoder by choosing any two digits from the test set. What do you observe regarding the transition from on digit to the other?

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.1a - Linear Interpolation in Latent Space
# This code demonstrates how to:
# 1. Take two images from the dataset
# 2. Encode them into the latent space
# 3. Create interpolated points between their latent representations
# 4. Decode the interpolated points back to images

#######################################################################
#                       ** START OF YOUR CODE **
#######################################################################

# Number of interpolation steps between the two images
# num_steps = 10

# # Get a batch of training images
# data_iter = iter(hotdogdata_loader_train_112)
# images, _ = next(data_iter)
# print(f"Loaded batch of images with shape: {images.shape}")

# # Select first two images and move to device
# image1 = images[0,:,:,:].to(device)
# image2 = images[1,:,:,:].to(device)
# print(f"Individual image shape: {image1.shape}")

# encoded1 = sd_vae.encode(image1)
# encoded2 = sd_vae.encode(image2)

# # Create interpolated points in latent space
# interpolated_embeddings = []
# for alpha in torch.linspace(0, 1, num_steps):
#     interpolated_tensor = (1 - alpha) * encoded1 + alpha * encoded2
#     interpolated_embeddings.append(interpolated_tensor)
# interpolated_embeddings = torch.stack(interpolated_embeddings)

# print(f"Shape of interpolated embeddings: {interpolated_embeddings.shape}")         

# # Decode interpolated points back to images
# with torch.no_grad():
#     interpolated_images = sd_vae.decode(interpolated_embeddings)
#     print(f"Shape of decoded interpolated images: {interpolated_images.shape}")

# def imshow(img, ax):
#     """Display an image on the given matplotlib axis"""
#     img = img.squeeze().permute(1, 2, 0)
#     ax.imshow(img.cpu().numpy())
#     ax.axis('off')

# # Create visualization of original images and interpolations
# fig, axes = plt.subplots(1, interpolated_images.size(0) + 2, figsize=(20, 5))

# # Show first original image
# imshow(image1, axes[0])
# axes[0].set_title('Original Image 1')

# # Show interpolated images
# for i in range(interpolated_images.size(0)):
#     imshow(interpolated_images[i], axes[i + 1])
#     axes[i + 1].set_title(f'{i*10}% of Image 2')

# # Show second original image
# imshow(image2, axes[-1])
# axes[-1].set_title('Original Image 2')

# plt.suptitle('Linear Interpolation Between Two Images in Latent Space', y=0.75)
# plt.tight_layout()
# plt.show()

#######################################################################
#                       ** END OF YOUR CODE **
####################################################################### 


# %% [markdown]
# <!-- END QUESTION -->
# 
# ### Part 2.1b - Sample visualisation (2 points)
# visualisation (1 point), written answer (1 point)

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.1b - Visualization of VAE Results
# This section demonstrates reconstruction and generation capabilities of the trained VAE

# from torchvision.utils import save_image, make_grid

# # Helper function to denormalize images if needed
# def denorm(x):
#     return x

# # 1. Visualize Input Images
# print('\n1. Displaying Original Input Images from Test Set')
# print('-'*70)
# sample_inputs, _ = next(iter(hotdogdata_loader_test_112))
# fixed_input = sample_inputs[0:32, :, :, :]
# input_grid = make_grid(denorm(fixed_input), nrow=8, padding=2, normalize=False,
#                       scale_each=False, pad_value=0)
# plt.figure()
# plt.title('Original Test Set Images')
# show(input_grid)

# # 2. Visualize Reconstructed Images
# print('\n2. Displaying VAE Reconstructions')
# print('-'*70)
# print('The VAE should learn to accurately reconstruct the input images')

# with torch.no_grad():
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     # CODE: Implement the reconstruction process:
#     # 1. Move input images to device
#     # 2. Encode images to get latent embeddings
#     # 3. Decode latent embeddings back to images
#     #######################################################################
#     fixed_input = fixed_input.to(device)
#     recon_emb = sd_vae(fixed_input)
#     recon_batch = sd_vae.decode(recon_emb)
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     #######################################################################
    
#     recon_grid = make_grid(denorm(recon_batch.cpu()), nrow=8, padding=2, normalize=False,
#                           scale_each=False, pad_value=0)
#     plt.figure()
#     plt.title('VAE Reconstructed Images')
#     show(recon_grid)

# # 3. Generate New Images from Random Noise
# print('\n3. Displaying Generated Images from Random Noise')
# print('-'*70)
# print('The VAE should generate plausible new images from random latent vectors')

# n_samples = 256
# print(f'Latent embedding shape: {recon_emb.shape}')
# z = torch.randn_like(recon_emb).to(device)

# with torch.no_grad():
#     #######################################################################
#     #                       ** START OF YOUR CODE **
#     # CODE: Implement the generation process:
#     # 1. Sample random noise vectors from normal distribution
#     # 2. Decode noise vectors to generate new images
#     #######################################################################
#     samples = sd_vae.decode(z)
#     #######################################################################
#     #                       ** END OF YOUR CODE **
#     #######################################################################
    
#     samples_grid = make_grid(denorm(samples.cpu()), nrow=16, padding=2, normalize=False,
#                            scale_each=False, pad_value=0)
#     plt.figure(figsize=(8,8))
#     plt.title('VAE Generated Images from Random Noise')
#     show(samples_grid)

# %% [markdown]
# ### Question 
# 
# The quality of random samples from the VAE's latent space are poor despite using a well-trained VAE. Please detail why this is the case and why moving to latent diffusion models provides an effective solution. In your answer, discuss the limitations of random sampling and explain how latent diffusion models address these challenges.
# 

# %% [markdown]
# ### Your Answer (1 point)

# %% [markdown]
# When randomly sampling from the learned latent space, there is no structure to the sampling other than the knowledge that the prior should be the isotropic Gaussian. In reality this space ends up being imperfectly structured, with different features overlapping in the latent space and some areas not having any meaningful corresponding features (gaps/discontinuities in the latent space). When this space is randomly sampled from, the result is often not meaningful especially with higher dimensional data.
# 
# Latent diffusion models fix this by providing a more structured and continuous latent space, and the sampling process becomes guided, refining to a meaningful output in which there is some control over the generated features.

# %% [markdown]
# <!-- END QUESTION -->
# 
# ## Part 2.2 - Implementing a Latent Diffusion Model (32 points)

# %% [markdown]
#  Whilst we provide some details below, for an excellent high-level overview of diffusion models, we highly recommend reading Lilian Weng's blog post:
#  https://lilianweng.github.io/posts/2021-07-11-diffusion-models/
# 
#  However, you will still need to carefully study the mathematical details in the original DDPM paper 
#  (https://arxiv.org/abs/2006.11239) to implement the model correctly. We'll first build the pre-computed 
#  schedules for the DDPM, then implement the noise predictor model, and finally the DDPM itself. While the DDPM 
#  can be used on images directly or on embedding latent codes (as we can generate with our Stable Diffusion VAE), 
#  we'll focus on latent diffusion since the latent codes are much smaller and training is significantly faster. 
#  This is also practical since we don't have the compute power to use DDPM directly on our 112x112 hot dog images.
# 
# 

# %% [markdown]
# ### Background 
# 
# 
# 
#  Diffusion models learn to gradually denoise data by reversing a fixed forward diffusion process. The process works in two phases:
# 
# 
# 
#  #### Forward Diffusion 
# 
#  We define a forward process that gradually adds Gaussian noise to an image x₀ over T timesteps:
# 
# 
# 
#  $q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t\mathbf{I})$
# 
# 
# 
#  where βₜ is a variance schedule that controls the noise level. This can be written in closed form:
# 
# 
# 
#  $q(x_t|x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)\mathbf{I})$
# 
# 
# 
#  where $\bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$
# 
# 
# 
#  #### Reverse Diffusion 
# 
#  We train a model to reverse this process by predicting the noise at each step:
# 
# 
# 
#  $p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t,t), \sigma_t^2\mathbf{I})$
# 
# 
# 
#  The mean is predicted by our noise prediction model:
# 
# 
# 
#  $\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t))$
# 
# 
# 
#  #### Training Objective 
# 
#  We train the model to predict the noise ε added during the forward process:
# 
# 
# 
#  $\mathcal{L} = \mathbb{E}_{t,x_0,\epsilon}[\|\epsilon - \epsilon_\theta(x_t,t)\|_2^2]$
# 
# 
# 
#  where:
# 
#  - t is sampled uniformly from [1,T]
# 
#  - x₀ is sampled from the training data
# 
#  - ε is sampled from N(0,I)
# 
#  - xₜ is computed using the reparameterization trick
# 
# 
#  #### Latent Diffusion 
# 
#  Rather than operating directly on pixels, we'll apply diffusion in the latent space of a pre-trained VAE:
# 
#  1. Encode images to latent space using VAE encoder
# 
#  2. Apply diffusion process to latent vectors
# 
#  3. Decode generated latents to images
# 
# 
# 
#  This significantly reduces computational cost while maintaining generation quality.
# 

# %% [markdown]
# ### Part 2.2a - Implement Pre-Computed DDPM Schedules (5 points)
# 
# The DDPM process requires several pre-computed schedules that control how noise is added and removed during training and sampling. These schedules are carefully designed to:
# 
# 1. Gradually corrupt the data with noise in a controlled way during the forward process
# 2. Allow the model to learn to denoise effectively during training  
# 3. Enable high-quality sample generation during the reverse process
# 
# The key schedules are:
# 
# Linear noise schedule $\beta_t$ that increases from $\beta_1$ to $\beta_2$:
# 
# $\beta_t = \beta_1 + (\beta_2 - \beta_1)\frac{t}{T}$
# 
# This schedule starts with small noise ($\beta_1$) and gradually increases to larger noise ($\beta_2$), allowing for:
# - Initial steps that preserve more image structure
# - Later steps that add more randomness
# 
# Alpha values derived from betas:
# $\alpha_t = 1 - \beta_t$
# 
# Cumulative product of alphas:
# $\bar{\alpha}_t = \prod_{i=1}^t (1 - \beta_i)$
# 
# Other important quantities and their purposes:
# - $\frac{1}{\sqrt{\alpha_t}}$: Used in mean calculation to properly scale the denoising prediction
# - $\sqrt{\beta_t}$: Controls the standard deviation of noise added at each step  
# - $\sqrt{\bar{\alpha}_t}$: Coefficient for $x_0$ term - determines how much original signal remains
# - $\sqrt{1-\bar{\alpha}_t}$: Coefficient for noise term - determines how much noise has accumulated
# 
# These values enable us to:
# 1. Sample from the forward process (adding noise):
# $q(x_t|x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)\mathbf{I})$
# 
# 2. Sample from the reverse process (removing noise):
# $p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t,t), \sigma_t^2\mathbf{I})$
# 
# The careful balancing of these schedules is crucial for stable training and high-quality generation.

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.2a IN THIS CELL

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
    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################
    t = torch.arange(0, T+1).float()
    beta_t = beta1 + (beta2 - beta1) * t / T
    alpha_t = 1 - beta_t
    oneover_sqrta = alpha_t.rsqrt()
    sqrt_beta_t = beta_t.sqrt()
    alphabar_t = torch.cumprod(alpha_t, dim=0)
    sqrtab = alphabar_t.sqrt()
    sqrtmab = (1-alphabar_t).sqrt()
    mab_over_sqrtmab_inv = (1 - alpha_t) / (1 - alphabar_t).sqrt()
    
    # print("t: ", t)
    # print("beta_t: ", beta_t)
    # print("alpha_t: ", alpha_t)
    # print("oneover_sqrta: ", oneover_sqrta)
    # print("sqrt_beta_t: ", sqrt_beta_t)
    # print("alphabar_t: ", alphabar_t)
    # print("sqrtab: ", sqrtab)
    # print("sqrtmab: ", sqrtmab)
    # print("mab_over_sqrtmab_inv: ", mab_over_sqrtmab_inv)
    #######################################################################
    #                       ** END OF YOUR CODE **
    ####################################################################### 

    return {
        "alpha_t": alpha_t,  # \alpha_t
        "oneover_sqrta": oneover_sqrta,  # 1/\sqrt{\alpha_t}
        "sqrt_beta_t": sqrt_beta_t,  # \sqrt{\beta_t}
        "alphabar_t": alphabar_t,  # \bar{\alpha_t}
        "sqrtab": sqrtab,  # \sqrt{\bar{\alpha_t}}
        "sqrtmab": sqrtmab,  # \sqrt{1-\bar{\alpha_t}}
        "mab_over_sqrtmab": mab_over_sqrtmab_inv,  # (1-\alpha_t)/\sqrt{1-\bar{\alpha_t}}
    }

# %%
# ddpm_schedules(0.1,0.9,10)

# %%
# import otter
# grader=otter.Notebook("dl_cw2.ipynb")
# grader.check("Q2.2a DDPM Schedule")

# %% [markdown]
# <!-- END QUESTION -->
# 
# 

# %%
# def plot_ddpm_schedules(beta1: float, beta2: float, T: int):
#     """
#     Plots the DDPM schedules to visualize how they change over timesteps.
    
#     Args:
#         beta1: Starting value of noise schedule
#         beta2: Ending value of noise schedule  
#         T: Number of timesteps
#     """
#     schedules = ddpm_schedules(beta1, beta2, T)
    
#     explanations = {
#         "alpha_t": "Complement of noise level (1-β)\nControls signal preservation",
#         "oneover_sqrta": "Scaling factor 1/√α\nUsed in denoising prediction",
#         "sqrt_beta_t": "√β: Standard deviation\nof noise added per step",
#         "alphabar_t": "ᾱ: Cumulative product of (1-β)\nTotal signal remaining",
#         "sqrtab": "√ᾱ: Coefficient for x₀\nScales original image",
#         "sqrtmab": "√(1-ᾱ): Coefficient for ε\nScales noise component",
#         "mab_over_sqrtmab": "(1-α)/√(1-ᾱ)\nPosterior variance scaling"
#     }
    
#     plt.figure(figsize=(15, 10))
    
#     # Plot each schedule on separate subplots
#     for idx, (name, values) in enumerate(schedules.items(), 1):
#         plt.subplot(3, 3, idx)
#         plt.plot(values.numpy())
#         plt.title(f"{name}\n{explanations[name]}", fontsize=10)
#         plt.xlabel('Timestep')
#         plt.ylabel('Value')
#         plt.grid(True)
    
#     plt.tight_layout()
#     plt.show()

# plot_ddpm_schedules(0.0001, 0.02, 1000)

# %% [markdown]
#  ### Part 2.2b - Noise Predictor Model (10 points)
# 
#  The noise predictor model is a crucial component of the diffusion process that learns to predict and remove noise from images. It takes a noisy image and timestep as input and predicts the noise that was added, enabling the gradual denoising process.
# 
#  Define a $R_n \rightarrow R_n$ noise predictor model with the following options:
# 
#  1. Simple CNN Approach (6 points):
#     * A basic multi-layer CNN that maps noisy images to predicted noise
#     * Simpler architecture but can still be effective for denoising
#     * Example structure: Multiple conv layers with increasing then decreasing channels
# 
#  2. U-Net Approach (+2 points):
#     * More sophisticated architecture commonly used in diffusion models
#     * Includes skip connections to preserve spatial information
#     * Better at capturing both local and global image features
# 
#  3. Positional Encoding (+2 points):
#     * Add timestep embeddings to help the model understand the noise level
#     * Can be implemented as sinusoidal embeddings or learned embeddings
#     * Critical for conditioning the model on different timesteps
# 
#  Requirements:
#  * The model MUST NOT exceed 20M parameters
#  * Implementing both architectures (CNN and UNet) will not yield additional points
#  * Choose one approach and implement it well
# 
# 

# %% [markdown]
# _Type your answer here, replacing this text._

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.2b simple CNN IN THIS CELL (or use cell below for UNet with or without positional encoding)

# from torchvision.utils import save_image, make_grid
# import torch.nn as nn

# block = lambda ic, oc: nn.Sequential(
#     nn.Conv2d(ic, oc, 7, padding=3),
#     nn.BatchNorm2d(oc),
#     nn.LeakyReLU(),
# )

# class SimpleEpsModel(nn.Module):
#     """
#     Basically, any universal R^n -> R^n model should work for denoising, so try some very simple CNN.
#     """

#     def __init__(self, n_channel: int) -> None:
#         super(SimpleEpsModel, self).__init__()
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         ...
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         #######################################################################

#     def forward(self, x, t) -> torch.Tensor:
#         #######################################################################
#         #                       ** START OF YOUR CODE **
#         #######################################################################
#         # In the paper, they used Tr-like positional embeddings but t is not absolutly necessary, depending on your model.
#         ...
#         #######################################################################
#         #                       ** END OF YOUR CODE **
#         #######################################################################
    
# eps_model = SimpleEpsModel(4)
# print("Num params: ", sum(p.numel() for p in eps_model.parameters()))

# %%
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
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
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
            # self.transform = nn.MaxPool2d(kernel_size=2, ceil_mode=True)
            self.transform = nn.Conv2d(out_ch, out_ch, kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        # define both for gradient purposes
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu1 = nn.LeakyReLU(negative_slope=0.1)
        self.relu2 = nn.LeakyReLU(negative_slope=0.1)
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def forward(self, x, t):
        """
        Forward pass of the block.
        
        Args:
            x (torch.Tensor): Input feature maps
            t (torch.Tensor): Time embeddings
            
        Returns:
            torch.Tensor: Transformed feature maps
        """
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        # print("in shape: ", x.shape)
        # First Conv + Norm + Activation
        h = self.relu1(self.bnorm1(self.conv1(x)))
        # print("conv1out: ", h.shape)
        # Process time embeddings
        time_emb = self.time_fc(t)
        
        # Add two dummy spatial dimensions to match feature map
        time_emb = time_emb[(..., ) + (None, ) * 2]
        # Add time information to features
        h = h + time_emb
        
        # Second Conv + Norm + Activation
        h = self.relu2(self.bnorm2(self.conv2(h)))
        # print("conv2out: ", h.shape)
        # Final transformation (up/downsampling)
        h = self.transform(h)
        # print("out shape: ", h.shape)
        
        return h
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Creates sinusoidal positional embeddings for time steps.
    Uses alternating sine and cosine functions at different frequencies.
    
    Args:
        dim (int): Dimension of the embeddings
    """
    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################
    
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
    
    #######################################################################
    #                       ** END OF YOUR CODE **
    #######################################################################

    def forward(self, time):
        """
        Compute positional embeddings for given timesteps.
        
        Args:
            time (torch.Tensor): Tensor of timesteps
            
        Returns:
            torch.Tensor: Position embeddings of shape (batch_size, dim)
        """
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        # print(time.shape)
        # length = time.shape[0]
        embeddings = self.positionalencoding1d(self.dim, time)
        # print(embeddings)
        return embeddings
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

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
        
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        # Initial projection of image
        self.conv0 =  nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        # Downsampling path
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim) 
                                   for i in range(len(down_channels)-1)])
        # Bottleneck block
        # self.bottleneck = Block(down_channels[-1], down_channels[-1], time_emb_dim)
        # assert down_channels[-1] == up_channels[0]
        # self.bottleneck = nn.Sequential(
        #     nn.Conv2d(down_channels[-1], up_channels[0], 3, padding=1),
        #     nn.BatchNorm2d(down_channels[0]),
        #     nn.LeakyReLU(negative_slope=0.1),
            
        #     nn.ConvTranspose2d(up_channels[0], down_channels[-1], 3, padding=1),
        #     nn.BatchNorm2d(down_channels[-1]),
        #     nn.LeakyReLU(negative_slope=0.1)
        # )

        # Upsampling path
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True) 
                                 for i in range(len(up_channels)-1)])

        # Final projection to output channels - 1x1 convolution
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def forward(self, x, timestep):
        """
        Forward pass of the U-Net.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)
            timestep (torch.Tensor): Current timestep for conditioning
            
        Returns:
            torch.Tensor: Output tensor of same shape as input
        """
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        # print("112")
        # print(x.shape)
        # print(timestep)
        # Get time embeddings
        t = self.time_mlp(timestep)
        # print("mlp done")
        # print(t)
        # Initial convolution
        x = self.conv0(x)
        # print(x.shape)
        
        # Store intermediate outputs for skip connections
        residual_inputs = []
        # Downsampling path
        for down in self.downs:
            # print("down")
            # print("in: ", x.shape)
            x = down(x, t)
            # print("out: ", x.shape)
            residual_inputs.append(x)
            # print(x)
            # print(x.shape)
            
        # Bottleneck
        # x = self.bottleneck(x, t)
        # print(x.shape)
        
        # Upsampling path with skip connections
        for up in self.ups:
            residual_x = residual_inputs.pop()
            # print(residual_x.shape)
            # print(x.shape)
            # print("concat")
            # print(residual_x.shape)
            # print(x.shape)
            # if x.shape[-2:] != residual_x.shape[-2:]:
                # Adjust size using interpolation or padding
                # x = nn.functional.interpolate(x, size=residual_x.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat((x, residual_x), dim=1)  # Skip connection
            # print("up")
            x = up(x, t)
            # print(x.shape)
            
        return self.output(x)
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

# Test the model, your latent input shape will only be [4,14,14], which means that kernel sizes can quickly get larger than input sizes
input_tensor = torch.randn(1, 4, 14, 14)
timestep = torch.tensor([1.0])

UNetModel = SimpleUnet()
output = UNetModel(input_tensor, timestep)
print("Output shape:", output.shape)
print("Num params: ", sum(p.numel() for p in UNetModel.parameters()))


# %% [markdown]
# <!-- END QUESTION -->
# 
# ### Part 2.2c - Definition of the DDPM (10 points)
# 
# Now we define the DDPM. Remember that the noise predictor model's task is only to predict the amount of noise between time step $T$ and $T+n$.

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.2c IN THIS CELL 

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
        #######################################################################
        #                       ** START OF YOUR CODE **
        ####################################################################### 
        # Step 1: Sample timestep t if not provided
        if t is None:
            t = torch.randint(1, self.n_T + 1, (x.shape[0],), device=device)
            # t = torch.randint(1, self.n_T + 1, (x.shape[0],))
            # t = torch.randint(1, self.n_T + 1, ())
        else:
            t = torch.tensor([t], device=device).repeat(x.shape[0])
            # t = torch.tensor([t]).repeat(x.shape[0])
        # print(t)
            
        # print("001")
            
        # Step 2: Sample noise from normal distribution
        eps = torch.randn_like(x)  # ε ~ N(0, 1)
        # print("002")
        
        # Step 3: Create noised input x_t using the forward process
        # x_t = √(αbar_t) * x_0 + √(1-αbar_t) * ε
        
        # print("sqrtab shape: ", self.sqrtab.shape)
        # print("x shape: ", x.shape)
        # print("sqrtmab shape: ", self.sqrtmab.shape)
        # print("eps shape: ", eps.shape)
        # print("\nsqrtab: ", self.sqrtab.shape, "\nexpand: ", self.sqrtab[t].view(-1, 1, 1, 1).shape)
        x_t = self.sqrtab[t].view(-1, 1, 1, 1) * x + self.sqrtmab[t].view(-1, 1, 1, 1) * eps
        # print("003")
        # Step 4 & 5: Predict noise using eps_model and return loss
        # Note: timesteps are normalized to [0,1] range for the model
        
        # I think add init with channels?
        # print("111")
        eps_pred = self.eps_model(x_t, t / self.n_T)  # Normalize t to [0, 1]
        # print("222")
        loss = self.criterion(eps_pred, eps)
        
        return loss, eps, x_t
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
    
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
        
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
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
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################
        return x_i

# %% [markdown]
# <!-- END QUESTION -->
# 
# ### Part 2.2d - Forward Diffusion Visualisation (7 points)
# 
# Let's try if the forward process works. Provide 10 samples of a randomly chosen hot-dog between time steps T = 0 (min) to T = 1000 (max), encode it, gradually noise the latent code with your forward model and decode it again. 
# Hint: no training is required for this step.
# 
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/example_noise.png" alt="Hot-dog Generator Model" width="700">
# 
# *Figure 4: here is an example how this could look like.* 
# 
# 

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.2d IN THIS CELL 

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

#######################################################################
#                       ** START OF YOUR CODE **
#######################################################################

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

# with torch.no_grad():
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
    # print("idx: ", idx)
    # Create timestep tensor
    t = torch.tensor([idx], device=device)
    # t = torch.tensor([idx])
    # t = torch.arange(idx, idx+stepsize)
    # print("t: ", t)
    
    plt.subplot(1, num_images + 1, int(idx/stepsize) + 1)
    plt.axis('off')
    
    _, _, img = ddpm(emb, t)
    # print("img: ", img)
    img = sd_vae.decode(img)
    show_tensor_image(img)
# plt.tight_layout()  # Adjust spacing between subplots
print("\nVisualization complete - observe how the image becomes increasingly noisy over time")

#######################################################################
#                       ** END OF YOUR CODE **
#######################################################################  


# %% [markdown]
# <!-- END QUESTION -->
# 
# <h3> Hotdog or not? </h3>
# 
# We provide a ready made food classifier for evaluation. The hot dog category is 55 in the classifier's output.
# This classifier is a ResNet model trained on a large food image dataset with 101 categories.
# It outputs a probability distribution over all food categories, where index 55 corresponds to hot dogs.
# We will use this classifier to evaluate how realistic our generated hot dog images are by checking
# the confidence score (probability) it assigns to the hot dog category.

# %%
from icl_dl_cw2_utils.utils.food_resnet import HotDogClassifier
hotdogclassifier = HotDogClassifier(checkpoint_path=content_path/'checkpoints/classifier/hotdogdetect_checkpoint.pth')

# %% [markdown]
# ## Part 2.3 - Training the Latent Diffusion Model (15 points)
# 
# In this section, you will train a Latent Diffusion Model (LDM) to generate hot dog images. Here are the key steps and considerations:
# 
# ### Training Process
# 1. First, encode your training hot dog images into the latent space using the pre-trained VAE encoder
# 2. Train the DDPM model on these latent representations
# 3. The training process typically takes 30-60 minutes to see initial meaningful results
# 
# ### What to Expect During Training
# * Initial epochs (first ~20-30): The generated images will look like pure noise
# * Middle epochs: You'll start seeing food-like textures and patterns emerge
# * Later epochs: The images should begin (very crudely) resembling hot dogs
# * Note: More training time doesn't always mean better results - watch for overfitting
# 
# ### Success Criteria
# * Your goal is to generate images with hotdog likeness exceeding or roughly matching the examples provided in figure 6 
# * Save both your model weights and the successful generated image(s)
# 
# ### Model Architecture Options
# You have two main choices for the noise prediction network:
# 1. SimpleEpsModel (~16M parameters)
#    * Faster initial convergence (~20 epochs)
#    * May plateau in quality relatively early
#    * Example results shown in Figure 5
#    
# 2. SimpleUnet with positional encoding (~16M parameters)
#    * Takes longer to show initial results (~30 epochs)
#    * Often achieves better final quality
#    * Example results shown in Figure 6
# 
# ### Example Results
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/53hotdog.png" alt="Hot-dog Generator Model" width="200">
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/80hotdog.png" alt="Hot-dog Generator Model" width="200">
# 
# *Figure 5: Examples of generated hot dogs using SimpleEpsModel. Left: 53% confidence score, Right: 80% confidence score. Generated after 1 hour of training with 16M parameters.* 
# 
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/unethotdog1.png" alt="Hot-dog Generator Model" width="200">
# <img src="https://www.doc.ic.ac.uk/~bkainz/teaching/DL/unethotdog2.png" alt="Hot-dog Generator Model" width="200">
# 
# *Figure 6: Examples of generated hot dogs using UNet with positional encoding. These results demonstrate better texture and structural coherence compared to SimpleEpsModel. Generated after 1 hour of training with 16M parameters.*
# 
# ### Tips for Success
# * Monitor your training loss - it should generally decrease over time
# * Save checkpoints periodically in case you need to revert to a better model
# * Try both model architectures to see which works better for your setup
# * Consider using a smaller batch size if you run into memory issues
# 

# %% [markdown]
# <!-- BEGIN QUESTION -->
# 
# 

# %%
# CODE FOR PART 2.2e IN THIS CELL 

#######################################################################
#                       ** START OF YOUR CODE **
#######################################################################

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

#######################################################################
#                       ** END OF YOUR CODE **
#######################################################################  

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
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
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
        
        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################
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

# %% [markdown]
# <!-- END QUESTION -->
# 
#  Congratulations on completing this exercise! We really hope you enjoyed exploring diffusion models and seeing how they can generate interesting images.
# 
#  To reach state-of-the-art performance, several improvements could be made:
#  1. Data: Using a much larger, high-quality dataset with more diverse food images
#  2. Compute: Training for longer with more powerful GPUs to handle larger models
#  3. Architecture: Using more sophisticated architectures like U-Net with attention
#  4. Resolution: Adding super-resolution models to generate higher-res outputs
#  5. Guidance: Implementing classifier-free guidance or classifier guidance
#  6. Conditioning: Adding text conditioning for more controlled generation
#  7. Training stability: Using techniques like gradient clipping and learning rate scheduling
# 
#  The current implementation provides a great foundation for understanding diffusion models.
#  Building on this, you could explore these advanced techniques to push the boundaries further!
# 

# %% [markdown]
# ### Sample Visualisation

# %%
# Generate a grid of images using the DDPM model
# print('Generating images...')
# print('-'*50)

# ddpm.eval() 
# with torch.no_grad():
#     # Generate a batch of images in latent space
#     n_samples = 36
    
#     # Generate samples in latent space using the DDPM's sample method
#     # Use the correct latent dimensions from earlier (latent_shape)
#     x_latent = ddpm.sample(n_samples, 
#                           (latent_shape[1], latent_shape[2], latent_shape[3]), 
#                           device)
    
#     # Decode the latent samples back to image space using the VAE decoder
#     x = sd_vae.decode(x_latent)
    
#     # Move to CPU and create grid
#     x = x.cpu()
#     grid = make_grid(x, nrow=6, padding=2, normalize=True,
#                     value_range=(-1, 1), scale_each=False, pad_value=0)
    
#     # Display results
#     plt.figure(figsize=(12,12))
#     show(grid)
#     plt.title('Generated Images')

# # %% [markdown]
# # ---
# # 
# # To double-check your work, the cell below will rerun all of the autograder tests.

# # %%
# grader.check_all()


