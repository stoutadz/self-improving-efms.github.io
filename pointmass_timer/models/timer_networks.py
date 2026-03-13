import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, NamedTuple, Sequence
import numpy as np

from pointmass_timer.utils.distance_converter import DistanceConverter


class MVNDiagParams(NamedTuple):
    """Parameters for diagonal multivariate normal distribution."""
    loc: torch.Tensor
    scale_diag: torch.Tensor


class CategoricalParams(NamedTuple):
    """Parameters for categorical distribution."""
    logits: torch.Tensor


class TIMERNetworkOutput(NamedTuple):
    """Output of TIMER network."""
    act_dist_params: MVNDiagParams
    dist_to_succ_dist_params: CategoricalParams


class DiagonalGaussian:
    """Diagonal Gaussian distribution."""

    def __init__(self, loc: torch.Tensor, scale_diag: torch.Tensor):
        self.loc = loc
        self.scale_diag = scale_diag

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Compute log probability."""
        var = self.scale_diag ** 2
        log_scale = torch.log(self.scale_diag + 1e-8)
        return -0.5 * (
                torch.sum((value - self.loc) ** 2 / var, dim=-1) +
                torch.sum(2 * log_scale + np.log(2 * np.pi), dim=-1)
        )

    def entropy(self) -> torch.Tensor:
        """Compute entropy."""
        return torch.sum(0.5 + 0.5 * np.log(2 * np.pi) + torch.log(self.scale_diag + 1e-8), dim=-1)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Sample from distribution."""
        eps = torch.randn(
            sample_shape + self.loc.shape,
            device=self.loc.device,
            dtype=self.loc.dtype
        )
        return self.loc + eps * self.scale_diag

    def mode(self) -> torch.Tensor:
        """Return mode of distribution."""
        return self.loc


class TIMERNetworks(nn.Module):
    """TIMER networks for action and distance prediction."""

    def __init__(
            self,
            layer_sizes: Sequence[int],
            action_dim: int,
            num_distance_bins: int,
            min_act_scale: float = 0.01,
            distance_converter: Optional[DistanceConverter] = None
    ):
        super().__init__()

        self.action_dim = action_dim
        self.num_distance_bins = num_distance_bins
        self.min_act_scale = min_act_scale

        # Action network
        act_layers = []
        for size in layer_sizes:
            act_layers.extend([
                nn.Linear(size if act_layers else 6, size),
                nn.ReLU()
            ])
        self.act_net = nn.Sequential(*act_layers) if act_layers else nn.Identity()

        self.act_loc = nn.Linear(layer_sizes[-1] if layer_sizes else 6, action_dim)
        self.act_scale = nn.Linear(layer_sizes[-1] if layer_sizes else 6, action_dim)

        # Distance network
        dist_layers = []
        for size in layer_sizes:
            dist_layers.extend([
                nn.Linear(size if dist_layers else 6, size),
                nn.ReLU()
            ])
        self.dist_net = nn.Sequential(*dist_layers) if dist_layers else nn.Identity()

        self.dist_logits = nn.Linear(layer_sizes[-1] if layer_sizes else 6, num_distance_bins, bias=False)

        # Initialize weights
        self._init_weights()

        self.distance_converter = distance_converter

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is self.act_loc or m is self.act_scale:
                    nn.init.uniform_(m.weight, -1e-4, 1e-4)
                    nn.init.constant_(m.bias, 0)
                elif m is self.dist_logits:
                    nn.init.uniform_(m.weight, -1e-4, 1e-4)
                else:
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> TIMERNetworkOutput:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 6) - concatenated [cur_pos, cur_vel, goal_pos]

        Returns:
            TIMERNetworkOutput with action and distance distributions
        """
        # Action head
        h_act = self.act_net(x)
        act_loc = self.act_loc(h_act)
        act_scale = F.softplus(self.act_scale(h_act)) + self.min_act_scale

        # Distance head
        h_dist = self.dist_net(x)
        dist_logits = self.dist_logits(h_dist)

        return TIMERNetworkOutput(
            act_dist_params=MVNDiagParams(loc=act_loc, scale_diag=act_scale),
            dist_to_succ_dist_params=CategoricalParams(logits=dist_logits)
        )

    def get_act_dist(self, act_params: MVNDiagParams) -> DiagonalGaussian:
        """Get action distribution."""
        return DiagonalGaussian(act_params.loc, act_params.scale_diag)

    def get_dist_dist(self, dist_params: CategoricalParams):
        """Get distance distribution (as categorical)."""
        return torch.distributions.Categorical(logits=dist_params.logits)

    def act_log_prob(self, act_params: MVNDiagParams, action: torch.Tensor) -> torch.Tensor:
        """Compute log probability of action."""
        return self.get_act_dist(act_params).log_prob(action)

    def sample_act(self, act_params: MVNDiagParams) -> torch.Tensor:
        """Sample action."""
        return self.get_act_dist(act_params).sample()

    def sample_act_mode(self, act_params: MVNDiagParams) -> torch.Tensor:
        """Get mode of action distribution."""
        return self.get_act_dist(act_params).mode()

    def dist_log_prob(self, dist_params: CategoricalParams, distance_idx: torch.Tensor) -> torch.Tensor:
        """Compute log probability of distance index."""
        return self.get_dist_dist(dist_params).log_prob(distance_idx)

    def sample_dist(self, dist_params: CategoricalParams) -> torch.Tensor:
        """Sample distance index."""
        return self.get_dist_dist(dist_params).sample()

    def sample_dist_mode(self, dist_params: CategoricalParams) -> torch.Tensor:
        """Get mode of distance distribution."""
        return torch.argmax(dist_params.logits, dim=-1)


def build_timer_networks(
        layer_sizes: Sequence[int],
        action_dim: int,
        num_distance_bins: int,
        min_act_scale: float = 0.01
) -> TIMERNetworks:
    """Build TIMER networks."""
    return TIMERNetworks(
        layer_sizes=layer_sizes,
        action_dim=action_dim,
        num_distance_bins=num_distance_bins,
        min_act_scale=min_act_scale
    )