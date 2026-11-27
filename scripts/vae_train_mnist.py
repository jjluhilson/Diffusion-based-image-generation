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


# Necessary Hyperparameters 
num_epochs = 125
learning_rate = 0.0028 #0.03
batch_size = 128
latent_dim = 32 # Choose a value for the size of the latent space

# Additional Hyperparameters 
# beta = 1
num_annealing_epochs = 20
lr_gamma = 0.5
lr_step_size = 50

# Mean and std of the training data
mean = 0.1307
std = 0.3081

# (Optionally) Modify transformations on input
transform = transforms.Compose([
    transforms.ToTensor(),
    # Don't normalise since we will use the Binary Cross-Entropy loss
    # as the data is nearly binary (see histogram plot in "Defining a Loss" section)
    #transforms.Normalize(mean, std),

    # We could add some data augmentation here (eg random rotations)
    # but to keep it simple we won't
])

# (Optionally) Modify the network's output for visualizing your images
def denorm(x):
    #transforms.Normalize(-mean/std, 1/std)
    return x

train_dat = datasets.MNIST(
    data_path, train=True, download=True, transform=transform
)
test_dat = datasets.MNIST(data_path, train=False, transform=transform)

loader_train = DataLoader(train_dat, batch_size, shuffle=True)
loader_test = DataLoader(test_dat, batch_size, shuffle=False)

# Don't change 
sample_inputs, _ = next(iter(loader_test))
fixed_input = sample_inputs[:32, :, :, :]
save_image(fixed_input, content_path/'results/vae/image_original.png')

# *CODE FOR PART 1.1a IN THIS CELL*

# Define any deep CNN/MLP network class here if needed
...

class VAE(nn.Module):                    
    def __init__(self, channels, latent_dim):
        super(VAE, self).__init__()
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        self.latent_dim = latent_dim
        
        # Encoder layers
        self.encoder = nn.Sequential(
            # nn.Conv2d(channels, 16, kernel_size=4, stride=2, padding=1),
            # nn.ReLU(),
            # nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            # nn.ReLU(),
            # nn.MaxPool2d(kernel_size=2),
            # nn.BatchNorm2d(32),
            # nn.Dropout2d(p=0.2),
    
            # nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            # nn.ReLU(),
            # nn.MaxPool2d(kernel_size=2),
            # nn.BatchNorm2d(64),
            # nn.Dropout2d(p=0.2)
            
            # nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=0),
            # nn.BatchNorm2d(128),
            # nn.ReLU(),
            # nn.Dropout2d(p=0.2),
            
            # nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=0),
            # nn.BatchNorm2d(256),
            # nn.ReLU(),
            # nn.Dropout2d(p=0.2)
            
            
            
            nn.Conv2d(channels, 32, kernel_size=4, stride=2, padding=1),
            # nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout2d(p=0.2),
    
            nn.Conv2d(32, 128, kernel_size=4, stride=2, padding=1),
            # nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout2d(p=0.2)
            
            # nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=0),
            # nn.BatchNorm2d(128),
            # nn.ReLU(),
            # nn.Dropout2d(p=0.2),
            
            # nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=0),
            # nn.BatchNorm2d(256),
            # nn.ReLU(),
            # nn.Dropout2d(p=0.2)
        )
        
        # Fully connected layers for mean and log variance
        # self.fc_mu = nn.Linear(256 * 1 * 1, latent_dim)
        # self.fc_logvar = nn.Linear(256 * 1 * 1, latent_dim)
        self.fc_mu = nn.Linear(128 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(128 * 7 * 7, latent_dim)
        
        # Decoder layers
        # self.decoder_fc = nn.Linear(latent_dim, 256 * 1 * 1)
        self.decoder_fc = nn.Linear(latent_dim, 128 * 7 * 7)
        self.decoder = nn.Sequential(
            
            nn.ConvTranspose2d(128, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout2d(p=0.2),
            
            nn.ConvTranspose2d(32, channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
    
    # We provide with a helper function in case it is useful
    # def make_layer_encode(self, block, in_channel, out_channel, stride, num_blocks, expand_ratio):
    #     layers = []
    #     for i in range(num_blocks):
    #         if i == 1:
    #             s = stride
    #         else:
    #             s = 1
    #         layers.append(block(in_channel, out_channel, s, expand_ratio))
    #         in_channel = out_channel
    #     return nn.Sequential(*layers)    

    def encode(self, x):
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        h = self.encoder(x)
        h = h.view(h.size(0), -1)  # Flatten the tensor
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
    
    def reparametrize(self, mu, logvar):
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 

    def decode(self, z):
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        h = self.decoder_fc(z)
        h = h.view(h.size(0), 128, 7, 7)  # Reshape to match the decoder input
        return self.decoder(h)
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
        # return z
    
    def forward(self, x):
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        out = self.decode(z)
        
        if torch.isnan(out).any() or torch.isinf(out).any():
            return None
        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
        return out, mu, logvar

model = VAE(1, latent_dim).to(device)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total number of parameters is: {}".format(params))
print(model)
# optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


# *CODE FOR PART 1.1b IN THIS CELL*

def loss_function_VAE(recon_x, x, mu, logvar, beta):
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
    
        # Reconstruction loss (Negative Log-Likelihood, NLL)
        # For binary data (e.g., MNIST), use binary cross-entropy
        # print("HI")
        NLL = F.binary_cross_entropy(recon_x, x, reduction='sum')
        
        # print("NLL: ", NLL)
        
        # For continuous data, use mean squared error
        # NLL = F.mse_loss(recon_x, x, reduction='sum')
        
        # KL Divergence (KLD)
        # KL divergence between q(z|x) and p(z) = N(0, I)
        KLD = -0.5 * beta * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        # print("KLD: ", KLD)
        
        # Total loss (beta-VAE formulation)
        # total_loss = NLL + beta * KLD
        
        return NLL + KLD, NLL, KLD

        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 

model = VAE(1, latent_dim).to(device)
model_path = content_path / f"checkpoints/vae/VAE_model_{latent_dim}.pth"

 #optional -- do this if you want to continue training on a previous training run
load_checkpoint = False
if os.path.exists(model_path) and load_checkpoint:
    print("loading existing model...")
    model.load_state_dict(torch.load(model_path))


optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
train_losses = []
test_losses = []
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = lr_step_size, gamma = lr_gamma)

# num_epochs = 10 #! For testing
for epoch in range(num_epochs):     
        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
       
        total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
        model.train()
        beta = min(1.0, epoch / num_annealing_epochs)
        for data, y in loader_train:
            # Move data to the device (e.g., GPU)
            data = data.to(device)
        
            # Zero the gradients
            optimizer.zero_grad()
            
            # Forward pass
            # print(data.shape)
            recon_x, mu, logvar = model(data)
            if torch.isnan(recon_x).any() or torch.isinf(recon_x).any():
                print("NaN or Inf values detected in the reconstructed tensor!")
                recon_x = None
                exit
                break
            # print(recon_x.shape)
            
            # Compute loss
            if torch.isnan(data).any() or torch.isinf(data).any():
                print("NaN or Inf values detected in the input tensor!")
            loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_NLL_loss += NLL.item()
            total_KLD_loss += KLD.item()
            
        train_losses.append([total_loss / len(loader_train.dataset), total_NLL_loss / len(loader_train.dataset), total_KLD_loss / len(loader_train.dataset)])

        total_loss, total_NLL_loss, total_KLD_loss = 0, 0, 0
        model.eval()
        with torch.no_grad():
            for data, y in loader_test:
                # Move data to the device
                data = data.to(device)
                
                # Forward pass
                recon_x, mu, logvar = model(data)
                
                # Compute loss
                loss, NLL, KLD = loss_function_VAE(recon_x, data, mu, logvar, beta)
                
                # Accumulate losses
                total_loss += loss.item()
                total_NLL_loss += NLL.item()
                total_KLD_loss += KLD.item()
        test_losses.append([total_loss / len(loader_test.dataset), total_NLL_loss / len(loader_test.dataset), total_KLD_loss / len(loader_test.dataset)])
        lr = optimizer.param_groups[0]['lr']
        print(f'Epoch: {epoch}, train loss = {train_losses[-1][0]:.2f}, train NLL loss = {train_losses[-1][1]:.2f}, train KLD loss = {train_losses[-1][2]:.2f}, test loss = {test_losses[-1][0]:.2f}, lr = {lr:.5f}')

        scheduler.step()

        #######################################################################
        #                       ** END OF YOUR CODE **
        ####################################################################### 
        # save the model
        if epoch % 5 == 0:
            with torch.no_grad():
                torch.save(model.state_dict(), model_path)
                
        if epoch == num_epochs - 1:
            with torch.no_grad():
                torch.jit.save(torch.jit.trace(model, (data), check_trace=False),
                    str(content_path/'checkpoints/vae/VAE_model_jit.pth'))