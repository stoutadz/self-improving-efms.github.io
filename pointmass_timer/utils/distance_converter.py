import numpy as np
import torch
import torch.nn.functional as F
from typing import Callable, NamedTuple


class DistanceConverters(NamedTuple):
    """Distance converters for discrete bins."""
    distance_to_network_format: Callable
    network_format_to_distance: Callable


def build_discrete_distance_converter(min_distance: float, max_distance: float, num_bins: int = 100):
    """Build distance converters for discrete bins."""
    bin_size = (max_distance - min_distance) / num_bins

    def distance_to_network_format(d):
        """Convert continuous distance to bin index."""
        if isinstance(d, torch.Tensor):
            d = torch.clamp(d, min_distance, max_distance - bin_size / 2.0)
            bin_index = torch.floor((d - min_distance) / bin_size).long()
        else:
            d = np.clip(d, min_distance, max_distance - bin_size / 2.0)
            bin_index = np.floor((d - min_distance) / bin_size).astype(np.int64)
        return bin_index

    dist_vals = np.linspace(min_distance, max_distance, num_bins + 1, endpoint=True, dtype=np.float32)[:-1]
    dist_vals_tensor = torch.from_numpy(dist_vals).float()

    def network_format_to_distance(logits):
        """Convert logits to expected distance."""
        if isinstance(logits, torch.Tensor):
            probs = F.softmax(logits, dim=-1)
            return torch.sum(dist_vals_tensor.to(logits.device) * probs, dim=-1)
        else:
            probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            return np.sum(dist_vals * probs, axis=-1)

    # Vectorized versions
    def vmap_distance_to_network_format(d):
        if isinstance(d, torch.Tensor):
            return distance_to_network_format(d)
        else:
            return np.array([distance_to_network_format(di) for di in d])

    def vmap_network_format_to_distance(logits):
        if isinstance(logits, torch.Tensor):
            return network_format_to_distance(logits)
        else:
            return np.array([network_format_to_distance(logits[i:i + 1])[0] for i in range(logits.shape[0])])

    return DistanceConverters(vmap_distance_to_network_format, vmap_network_format_to_distance)


class DistanceConverter:
    """Distance converter for discrete bins (non-module version)."""

    def __init__(self, min_distance: float, max_distance: float, num_bins: int):
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.num_bins = num_bins
        self.bin_size = (max_distance - min_distance) / num_bins

        # 使用普通属性而不是register_buffer
        dist_vals = np.linspace(min_distance, max_distance, num_bins + 1, endpoint=True)[:-1]
        self.dist_vals = torch.from_numpy(dist_vals).float()

    def to(self, device):
        """Move dist_vals to device."""
        self.dist_vals = self.dist_vals.to(device)
        return self

    def distance_to_index(self, d: torch.Tensor) -> torch.Tensor:
        """Convert continuous distance to bin index."""
        d = torch.clamp(d, self.min_distance, self.max_distance - self.bin_size / 2.0)
        return torch.floor((d - self.min_distance) / self.bin_size).long()

    def logits_to_distance(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to expected distance."""
        probs = F.softmax(logits, dim=-1)
        return torch.sum(self.dist_vals.to(logits.device) * probs, dim=-1)