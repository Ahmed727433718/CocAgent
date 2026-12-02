"""TitanBrain v2: CoordConv + SE-ResNet + 2D Spatial Transformer + FiLM Actor-Critic (small / pro / titan)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

TIER_CONFIGS = {
    "small": {"c1": 32,  "c2": 64,  "d_model": 128, "n_heads": 4, "n_tf": 2, "mlp": 256, "drop": 0.10},
    "pro":   {"c1": 64,  "c2": 128, "d_model": 192, "n_heads": 6, "n_tf": 3, "mlp": 384, "drop": 0.12},
    "titan": {"c1": 64,  "c2": 128, "d_model": 256, "n_heads": 8, "n_tf": 6, "mlp": 512, "drop": 0.15},
}


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1, self.fc2 = nn.Linear(ch, mid), nn.Linear(mid, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean(dim=(2, 3)))))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SEResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        g = min(16, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, ch)
        self.se = SEBlock(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.se(self.gn2(self.conv2(F.silu(self.gn1(self.conv1(x)))))) + x)


class TH19SuperBowlerNet(nn.Module):
    def __init__(self, in_channels: int = 10, diff_dim: int = 5, action_dim: int = 7, tier: str = "pro"):
        super().__init__()
        cfg = TIER_CONFIGS[tier]
        self.tier = tier
        c1, c2, dm, mlp = cfg["c1"], cfg["c2"], cfg["d_model"], cfg["mlp"]

        self.stem = nn.Sequential(nn.Conv2d(in_channels + 2, c1, 3, padding=1, bias=False), nn.GroupNorm(min(16, c1), c1), nn.SiLU(True), SEResBlock(c1))
        self.stage2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(min(16, c2), c2), nn.SiLU(True), SEResBlock(c2), SEResBlock(c2))
        self.stage3 = nn.Sequential(nn.Conv2d(c2, dm, 3, stride=2, padding=1, bias=False), nn.GroupNorm(min(16, dm), dm), nn.SiLU(True), SEResBlock(dm))

        self.pos_embed = nn.Parameter(torch.randn(1, 121, dm) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=dm, nhead=cfg["n_heads"], dim_feedforward=dm * 4, dropout=cfg["drop"], activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=cfg["n_tf"])

        self.film_gamma = nn.Linear(diff_dim, dm)
        self.film_beta = nn.Linear(diff_dim, dm)

        pdim = dm * 2 + diff_dim
        self.actor_trunk = nn.Sequential(nn.Linear(pdim, mlp), nn.LayerNorm(mlp), nn.SiLU(True), nn.Dropout(cfg["drop"]), nn.Linear(mlp, mlp // 2), nn.LayerNorm(mlp // 2), nn.SiLU(True))
        self.actor_mean = nn.Linear(mlp // 2, action_dim)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.65))

        self.critic_trunk = nn.Sequential(nn.Linear(pdim, mlp), nn.LayerNorm(mlp), nn.SiLU(True), nn.Linear(mlp, mlp // 2), nn.LayerNorm(mlp // 2), nn.SiLU(True))
        self.critic_value = nn.Linear(mlp // 2, 1)
        self.aux_head = nn.Linear(mlp // 2, 2)

        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 44), torch.linspace(-1.0, 1.0, 44), indexing="ij")
        self.register_buffer("coords", torch.stack([gx, gy], dim=0).unsqueeze(0))

    def _encode(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor) -> torch.Tensor:
        coords = self.coords.expand(spatial_grid.shape[0], -1, -1, -1).to(spatial_grid.dtype)
        x = self.stage3(self.stage2(self.stem(torch.cat([spatial_grid, coords], dim=1))))
        tokens = self.transformer(x.flatten(2).transpose(1, 2) + self.pos_embed)
        tokens = tokens * (1.0 + self.film_gamma(diff_onehot).unsqueeze(1)) + self.film_beta(diff_onehot).unsqueeze(1)
        return torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values, diff_onehot], dim=1)

    def forward(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor):
        feat = self._encode(spatial_grid, diff_onehot)
        mean = self.actor_mean(self.actor_trunk(feat))
        std = torch.exp(torch.clamp(self.actor_log_std, -2.5, 0.4)).expand_as(mean)
        return mean, std, self.critic_value(self.critic_trunk(feat))

    def sample_action(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor, deterministic: bool = False):
        mean, std, value = self.forward(spatial_grid, diff_onehot)
        if deterministic:
            return mean, torch.zeros(mean.shape[0], device=mean.device), value
        dist = Normal(mean, std)
        act = dist.sample()
        return act, dist.log_prob(act).sum(dim=-1), value

    def evaluate_actions(self, spatial_grid: torch.Tensor, diff_onehot: torch.Tensor, actions: torch.Tensor):
        mean, std, value = self.forward(spatial_grid, diff_onehot)
        dist = Normal(mean, std)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1), value.squeeze(-1)
