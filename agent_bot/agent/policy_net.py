"""
PyTorch Residual CNN Actor-Critic Network for TH19 Super Bowler + QC + Recall.
Input:
  - spatial_grid: (B, 10, 44, 44) float32 tensor from coc_th19_sim_v3 TH19AttackEnv.get_spatial_tensor()
  - diff_onehot:  (B, 5) float32 one-hot difficulty vector (no_modifiers -> esports)
Output:
  - action_mean:  (B, 7) continuous Gaussian mean [sin_qc, cos_qc, sin_push, cos_push, z_funnel, z_recall, z_tome]
  - action_std:   (B, 7) learnable exploration std
  - state_value:  (B, 1) Critic V(s) for PPO
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class TH19SuperBowlerNet(nn.Module):
    def __init__(self, in_channels: int = 10, diff_dim: int = 5, action_dim: int = 7):
        super().__init__()
        # Spatial feature pyramid: 44x44 -> 22x22 -> 11x11 -> 5x5
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResBlock(128),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Dual pooling (Avg + Max) preserves global base density AND sharp TH19 threat peaks (Monolith/Spiky/Firecracker)
        feat_dim = 128 * 2 + diff_dim
        self.shared_fc = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )
        self.actor_mean = nn.Linear(128, action_dim)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.6))
        self.critic = nn.Linear(128, 1)

    def forward(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor):
        x = self.stem(spatial_grid)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        avg_p = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(x, 1).flatten(1)
        h = torch.cat([avg_p, max_p, diff_onehot], dim=1)
        h = self.shared_fc(h)
        mean = self.actor_mean(h)
        std = torch.exp(torch.clamp(self.actor_log_std, -2.5, 0.5)).expand_as(mean)
        value = self.critic(h)
        return mean, std, value

    def sample_action(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor, deterministic: bool = False):
        mean, std, value = self.forward(spatial_grid, diff_onehot)
        if deterministic:
            return mean, torch.zeros(mean.shape[0], device=mean.device), value
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value

    def evaluate_actions(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor, actions: torch.Tensor):
        mean, std, value = self.forward(spatial_grid, diff_onehot)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value.squeeze(-1)
