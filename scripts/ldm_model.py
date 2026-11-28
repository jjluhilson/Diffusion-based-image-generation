"""Checkpoint-compatible no-bottleneck U-Net and the coursework DDPM sampler.

The architecture is copied from train_ddpm_no_bottleneck.py, matching the
notebook U-Net with its bottleneck removed. Sampling follows the notebook's
DDPM equations, with CPU-generated noise shared across inference devices.
Diffusion schedules are restored directly from the saved checkpoint.
"""

import math

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_fc = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2 * in_ch, out_ch, 3, padding=1)
            if out_ch == 256:
                self.transform = nn.ConvTranspose2d(
                    out_ch, out_ch, kernel_size=2, stride=2, output_padding=1
                )
            else:
                self.transform = nn.ConvTranspose2d(
                    out_ch, out_ch, kernel_size=2, stride=2
                )
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu1 = nn.LeakyReLU(negative_slope=0.1)
        self.relu2 = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x, t):
        h = self.relu1(self.bnorm1(self.conv1(x)))
        time_emb = self.time_fc(t)
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.relu2(self.bnorm2(self.conv2(h)))
        h = self.transform(h)
        return h


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def positionalencoding1d(self, d_model, timesteps):
        time_device = timesteps.device
        if d_model % 2 != 0:
            raise ValueError(
                f"Cannot use sin/cos positional encoding with odd dim (got dim={d_model:d})"
            )
        timesteps = timesteps.flatten()
        pe = torch.zeros(len(timesteps), d_model, device=time_device)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float, device=time_device)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(timesteps.unsqueeze(1).float() * div_term)
        pe[:, 1::2] = torch.cos(timesteps.unsqueeze(1).float() * div_term)
        return pe

    def forward(self, time):
        embeddings = self.positionalencoding1d(self.dim, time)
        return embeddings


class SimpleUnet(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        image_channels = in_channels
        down_channels = (128, 256, 512)
        up_channels = (512, 256, 128)
        out_dim = in_channels
        time_emb_dim = 256
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        self.downs = nn.ModuleList(
            [
                Block(down_channels[i], down_channels[i + 1], time_emb_dim)
                for i in range(len(down_channels) - 1)
            ]
        )
        self.ups = nn.ModuleList(
            [
                Block(up_channels[i], up_channels[i + 1], time_emb_dim, up=True)
                for i in range(len(up_channels) - 1)
            ]
        )
        self.output = nn.Conv2d(up_channels[-1], out_dim, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = self.conv0(x)
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)
        for up in self.ups:
            residual_x = residual_inputs.pop()
            x = torch.cat((x, residual_x), dim=1)
            x = up(x, t)
        return self.output(x)


class DDPM(nn.Module):
    """Load the trained noise predictor and diffusion buffers for inference."""

    def __init__(self, state_dict):
        super().__init__()
        self.eps_model = SimpleUnet()
        for name, value in state_dict.items():
            if "." not in name:
                self.register_buffer(name, torch.empty_like(value))
        self.n_T = state_dict["alpha_t"].numel() - 1
        self.load_state_dict(state_dict, strict=True)

    def sample(self, n_sample: int, size, device, t=0, generator=None) -> torch.Tensor:
        """Draw all noise on CPU, then denoise on the requested device."""
        x_i = torch.randn(n_sample, *size, device="cpu", generator=generator).to(device)
        for i in range(self.n_T, t, -1):
            t_tensor = torch.tensor([i], device=device).repeat(n_sample)
            t_tensor = t_tensor / self.n_T
            eps_pred = self.eps_model(x_i, t_tensor)
            mu_theta = self.oneover_sqrta[i].view(-1, 1, 1, 1) * (
                x_i - self.mab_over_sqrtmab[i].view(-1, 1, 1, 1) * eps_pred
            )
            z = (
                torch.randn(
                    x_i.shape, dtype=x_i.dtype, device="cpu", generator=generator
                ).to(device)
                if i > 1
                else 0
            )
            x_i = mu_theta + self.sqrt_beta_t[i].view(-1, 1, 1, 1) * z
        return x_i
