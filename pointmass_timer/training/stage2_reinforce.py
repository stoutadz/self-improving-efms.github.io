import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output

from pointmass_timer.envs.pointmass import Point2D
from pointmass_timer.models.timer_networks import TIMERNetworks
from pointmass_timer.utils.distance_converter import DistanceConverter
from pointmass_timer.data.dataset import generate_reinforce_dataset, REINFORCETuple, NormalizationStats


class REINFORCEDataset(torch.utils.data.Dataset):
    """PyTorch dataset for REINFORCE data."""

    def __init__(self, data: REINFORCETuple, normalize_stats: NormalizationStats):
        self.obs_cur_pos = torch.from_numpy(data.observation['cur_pos']).float()
        self.obs_cur_vel = torch.from_numpy(data.observation['cur_vel']).float()
        self.obs_goal_pos = torch.from_numpy(data.observation['goal_pos']).float()
        self.action = torch.from_numpy(data.action).float()
        self.weight = torch.from_numpy(data.weight).float()

        self.normalize_stats = normalize_stats

    def __len__(self):
        return len(self.obs_cur_pos)

    def __getitem__(self, idx):
        obs = {
            'cur_pos': self.obs_cur_pos[idx],
            'cur_vel': self.obs_cur_vel[idx],
            'goal_pos': self.obs_goal_pos[idx]
        }
        return {
            'observation': obs,
            'action': self.action[idx],
            'weight': self.weight[idx]
        }


class Stage2Trainer:
    """Trainer for Stage 2: Self-Improvement with REINFORCE."""

    def __init__(
            self,
            model: TIMERNetworks,
            distance_converter: DistanceConverter,
            normalize_stats: NormalizationStats,
            env: Point2D,
            learning_rate: float = 3e-4,
            global_minibatch_size: int = 64,
            global_batch_size: int = 2048,
            gamma: float = 0.9,
            max_distance: float = 140.0,
            global_norm_clip: float = 1.0,
            device: str = 'cuda'
    ):
        self.model = model
        self.distance_converter = distance_converter
        self.normalize_stats = normalize_stats
        self.env = env
        self.device = device
        self.gamma = gamma
        self.max_distance = max_distance
        self.global_norm_clip = global_norm_clip

        # Attach distance converter to model
        self.model.distance_converter = distance_converter

        # Training params
        self.global_minibatch_size = global_minibatch_size
        self.global_batch_size = global_batch_size
        self.num_minibatches = global_batch_size // global_minibatch_size

        self.per_device_batch_size = global_batch_size
        self.per_device_minibatch_size = global_minibatch_size

        # Move model to device
        self.model = model.to(device)

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Metrics
        self.metrics = defaultdict(list)

    def _get_model(self):
        """Get the underlying model."""
        return self.model

    def _process_batch(self, batch: Dict) -> Tuple[torch.Tensor, Dict]:
        """Process a batch of REINFORCE data."""
        obs_cur_pos = batch['observation']['cur_pos'].to(self.device)
        obs_cur_vel = batch['observation']['cur_vel'].to(self.device)
        obs_goal_pos = batch['observation']['goal_pos'].to(self.device)
        actions = batch['action'].to(self.device)
        weights = batch['weight'].to(self.device)

        # Concatenate observations
        obs = torch.cat([obs_cur_pos, obs_cur_vel, obs_goal_pos], dim=-1)

        # Forward pass
        outputs = self.model(obs)

        # Compute REINFORCE loss
        act_log_probs = self._get_model().act_log_prob(outputs.act_dist_params, actions)

        # Normalize weights
        normalized_weights = weights / self.max_distance

        loss = -torch.mean(normalized_weights * act_log_probs)

        metrics = {'reinforce_loss': loss.item()}

        return loss, metrics

    def collect_data(self, num_steps: int) -> Tuple[REINFORCETuple, Dict]:
        """Collect data using current policy."""
        data, stats = generate_reinforce_dataset(
            self.env, self._get_model(), self.normalize_stats,
            num_steps, self.gamma, self.max_distance, self.device
        )

        return data, stats

    def train_step(self, data: REINFORCETuple) -> Dict:
        """Perform one training step with collected data."""
        self._get_model().train()

        # Create dataset and loader
        dataset = REINFORCEDataset(data, self.normalize_stats)
        loader = DataLoader(
            dataset,
            batch_size=self.per_device_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=False
        )

        batch = next(iter(loader))
        batch_size = batch['observation']['cur_pos'].shape[0]
        minibatch_size = self.per_device_minibatch_size

        total_loss = 0.0

        for i in range(0, batch_size, minibatch_size):
            # 正确创建minibatch
            minibatch = {
                'observation': {
                    'cur_pos': batch['observation']['cur_pos'][i:i + minibatch_size],
                    'cur_vel': batch['observation']['cur_vel'][i:i + minibatch_size],
                    'goal_pos': batch['observation']['goal_pos'][i:i + minibatch_size]
                },
                'action': batch['action'][i:i + minibatch_size],
                'weight': batch['weight'][i:i + minibatch_size]
            }

            self.optimizer.zero_grad()
            loss, _ = self._process_batch(minibatch)
            loss.backward()

            # Gradient clipping
            if self.global_norm_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.global_norm_clip)

            self.optimizer.step()

            total_loss += loss.item()

        num_minibatches = batch_size // minibatch_size
        avg_loss = total_loss / num_minibatches

        return {'reinforce_loss': avg_loss}

    def train(self, num_steps: int):
        """Train for specified number of REINFORCE steps."""
        steps_per_update = self.num_minibatches
        num_updates = num_steps // steps_per_update

        pbar = tqdm(range(num_updates), desc="Stage 2 Training")

        for i in pbar:
            # Collect data
            data, stats = self.collect_data(self.global_batch_size)

            # Train step
            metrics = self.train_step(data)

            # Update metrics
            self.metrics['reinforce_loss'].append(metrics['reinforce_loss'])
            self.metrics['success_rate'].append(np.mean(stats['success']))
            self.metrics['return_mean'].append(np.mean(stats['return']))
            self.metrics['return_std'].append(np.std(stats['return']))
            self.metrics['len_mean'].append(np.mean(stats['len']))
            self.metrics['len_std'].append(np.std(stats['len']))
            self.metrics['max_len'].append(np.max(stats['len']))
            self.metrics['min_len'].append(np.min(stats['len']))

            # Update progress bar
            pbar.set_postfix({
                'loss': metrics['reinforce_loss'],
                'success': np.mean(stats['success'])
            })

            # Plot every 10 steps
            if i % 10 == 0:
                self._plot_progress()

    def _plot_progress(self):
        """Plot training progress."""
        clear_output(wait=True)

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))

        X = np.arange(len(self.metrics['reinforce_loss'])) * self.num_minibatches

        # REINFORCE loss
        axes[0].plot(X, self.metrics['reinforce_loss'])
        axes[0].set_title('REINFORCE Loss')
        axes[0].set_xlabel('REINFORCE Steps')

        # Success rate
        axes[1].plot(X, self.metrics['success_rate'])
        axes[1].set_title('Success Rate')
        axes[1].set_xlabel('REINFORCE Steps')

        # Return
        axes[2].plot(X, self.metrics['return_mean'], label='Mean')
        axes[2].fill_between(
            X,
            np.array(self.metrics['return_mean']) - np.array(self.metrics['return_std']),
            np.array(self.metrics['return_mean']) + np.array(self.metrics['return_std']),
            color='b', alpha=0.1, label='Std'
        )
        axes[2].set_title('Return Mean and Std')
        axes[2].set_xlabel('REINFORCE Steps')
        axes[2].legend()

        # Episode length
        axes[3].plot(X, self.metrics['len_mean'], label='Mean')
        axes[3].fill_between(
            X,
            np.array(self.metrics['len_mean']) - np.array(self.metrics['len_std']),
            np.array(self.metrics['len_mean']) + np.array(self.metrics['len_std']),
            color='b', alpha=0.1, label='Std'
        )
        axes[3].set_title('Episode Length Mean and Std')
        axes[3].set_xlabel('REINFORCE Steps')
        axes[3].legend()

        plt.tight_layout()
        plt.show()

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': dict(self.metrics)
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        print(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location=self.device)

        # Load model state
        self._get_model().load_state_dict(checkpoint['model_state_dict'])
        print("✅ Model weights loaded")

        # Load optimizer state (if exists)
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("✅ Optimizer state loaded")

        # Load metrics (if exists)
        if 'metrics' in checkpoint:
            self.metrics = defaultdict(list, checkpoint['metrics'])
            print(f"✅ Metrics loaded: {len(self.metrics)} keys")
        else:
            print("⚠️ No metrics found in checkpoint, initializing empty metrics")
            self.metrics = defaultdict(list)