import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output

from pointmass_timer.models.timer_networks import TIMERNetworks
from pointmass_timer.utils.distance_converter import DistanceConverter
from pointmass_timer.data.dataset import PointMassDataset, DataTuple, NormalizationStats


class Stage1Trainer:
    """Trainer for Stage 1: Supervised Fine-Tuning."""

    def __init__(
            self,
            model: TIMERNetworks,
            distance_converter: DistanceConverter,
            train_dataset: PointMassDataset,
            val_dataset: PointMassDataset,
            learning_rate: float = 3e-4,
            global_minibatch_size: int = 256,
            num_minibatches: int = 128,
            global_norm_clip: float = 1.0,
            device: str = 'cuda'
    ):
        self.model = model
        self.distance_converter = distance_converter
        self.device = device

        # Attach distance converter to model for easy access
        self.model.distance_converter = distance_converter

        # Adjust batch size
        self.per_device_minibatch_size = global_minibatch_size
        self.num_minibatches = num_minibatches
        self.global_batch_size = global_minibatch_size * num_minibatches
        self.per_device_batch_size = self.global_batch_size
        self.global_norm_clip = global_norm_clip

        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.per_device_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,  # 设为0避免多进程问题
            pin_memory=False
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.per_device_batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=0,
            pin_memory=False
        )

        # Move model to device
        self.model = model.to(device)

        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Training history
        self.losses = []
        self.act_log_probs = []
        self.dist_log_probs = []
        self.val_losses = []
        self.val_act_log_probs = []
        self.val_dist_log_probs = []

        self.step_count = 0
        self.train_iter = None
        self.val_iter = None

    def _process_batch(self, batch: Dict) -> Tuple[torch.Tensor, Dict]:
        """Process a batch of data."""
        # Move to device
        obs_cur_pos = batch['observation']['cur_pos'].to(self.device)
        obs_cur_vel = batch['observation']['cur_vel'].to(self.device)
        obs_goal_pos = batch['observation']['goal_pos'].to(self.device)
        actions = batch['action'].to(self.device)
        time_to_success = batch['time_to_success'].to(self.device)

        # Concatenate observations
        obs = torch.cat([obs_cur_pos, obs_cur_vel, obs_goal_pos], dim=-1)

        # Forward pass
        outputs = self.model(obs)

        # Compute losses
        # Action loss (negative log likelihood)
        act_log_prob = self.model.act_log_prob(outputs.act_dist_params, actions)
        act_loss = -act_log_prob.mean()

        # Distance loss
        dist_idx = self.distance_converter.distance_to_index(time_to_success)
        dist_log_prob = self.model.dist_log_prob(outputs.dist_to_succ_dist_params, dist_idx)
        dist_loss = -dist_log_prob.mean()

        total_loss = act_loss + dist_loss

        metrics = {
            'total_loss': total_loss.item(),
            'act_loss': act_loss.item(),
            'dist_loss': dist_loss.item(),
            'act_log_prob': act_log_prob.mean().item(),
            'dist_log_prob': dist_log_prob.mean().item()
        }

        return total_loss, metrics

    def train_step(self) -> Dict:
        """Perform one training step (multiple minibatches)."""
        self.model.train()

        # 确保train_iter存在
        if self.train_iter is None:
            self.train_iter = iter(self.train_loader)

        # Get batch
        try:
            batch = next(self.train_iter)
        except StopIteration:
            # 如果迭代器耗尽，重新创建
            self.train_iter = iter(self.train_loader)
            batch = next(self.train_iter)

        # Process minibatches
        batch_size = batch['observation']['cur_pos'].shape[0]
        minibatch_size = self.per_device_minibatch_size

        total_metrics = {
            'total_loss': 0.0,
            'act_log_prob': 0.0,
            'dist_log_prob': 0.0
        }

        for i in range(0, batch_size, minibatch_size):
            # 正确创建minibatch
            minibatch = {
                'observation': {
                    'cur_pos': batch['observation']['cur_pos'][i:i + minibatch_size],
                    'cur_vel': batch['observation']['cur_vel'][i:i + minibatch_size],
                    'goal_pos': batch['observation']['goal_pos'][i:i + minibatch_size]
                },
                'action': batch['action'][i:i + minibatch_size],
                'time_to_success': batch['time_to_success'][i:i + minibatch_size],
                'reward': batch['reward'][i:i + minibatch_size],
                'discount': batch['discount'][i:i + minibatch_size],
                'next_observation': {
                    'cur_pos': batch['next_observation']['cur_pos'][i:i + minibatch_size],
                    'cur_vel': batch['next_observation']['cur_vel'][i:i + minibatch_size],
                    'goal_pos': batch['next_observation']['goal_pos'][i:i + minibatch_size]
                }
            }

            self.optimizer.zero_grad()
            loss, metrics = self._process_batch(minibatch)
            loss.backward()

            # Gradient clipping
            if self.global_norm_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.global_norm_clip)

            self.optimizer.step()

            total_metrics['total_loss'] += metrics['total_loss']
            total_metrics['act_log_prob'] += metrics['act_log_prob']
            total_metrics['dist_log_prob'] += metrics['dist_log_prob']

            self.step_count += 1

        # Average over minibatches
        num_minibatches = batch_size // minibatch_size
        for k in total_metrics:
            total_metrics[k] /= num_minibatches

        return total_metrics

    def validate(self) -> Dict:
        """Run validation."""
        self.model.eval()

        # 确保val_iter存在
        if self.val_iter is None:
            self.val_iter = iter(self.val_loader)

        # Get batch
        try:
            batch = next(self.val_iter)
        except StopIteration:
            # 如果迭代器耗尽，重新创建
            self.val_iter = iter(self.val_loader)
            batch = next(self.val_iter)

        batch_size = batch['observation']['cur_pos'].shape[0]
        minibatch_size = self.per_device_minibatch_size

        total_metrics = {
            'total_loss': 0.0,
            'act_log_prob': 0.0,
            'dist_log_prob': 0.0
        }

        with torch.no_grad():
            for i in range(0, batch_size, minibatch_size):
                # 正确创建minibatch
                minibatch = {
                    'observation': {
                        'cur_pos': batch['observation']['cur_pos'][i:i + minibatch_size],
                        'cur_vel': batch['observation']['cur_vel'][i:i + minibatch_size],
                        'goal_pos': batch['observation']['goal_pos'][i:i + minibatch_size]
                    },
                    'action': batch['action'][i:i + minibatch_size],
                    'time_to_success': batch['time_to_success'][i:i + minibatch_size],
                    'reward': batch['reward'][i:i + minibatch_size],
                    'discount': batch['discount'][i:i + minibatch_size],
                    'next_observation': {
                        'cur_pos': batch['next_observation']['cur_pos'][i:i + minibatch_size],
                        'cur_vel': batch['next_observation']['cur_vel'][i:i + minibatch_size],
                        'goal_pos': batch['next_observation']['goal_pos'][i:i + minibatch_size]
                    }
                }

                _, metrics = self._process_batch(minibatch)

                total_metrics['total_loss'] += metrics['total_loss']
                total_metrics['act_log_prob'] += metrics['act_log_prob']
                total_metrics['dist_log_prob'] += metrics['dist_log_prob']

        num_minibatches = batch_size // minibatch_size
        for k in total_metrics:
            total_metrics[k] /= num_minibatches

        return total_metrics

    def train(self, num_steps: int, display_rate: int = 1):
        """Train for specified number of steps."""
        steps_per_update = self.num_minibatches
        num_updates = num_steps // steps_per_update

        pbar = tqdm(range(num_updates), desc="Stage 1 Training")
        for i in pbar:
            # Training step
            train_metrics = self.train_step()
            self.losses.append(train_metrics['total_loss'])
            self.act_log_probs.append(train_metrics['act_log_prob'])
            self.dist_log_probs.append(train_metrics['dist_log_prob'])

            # Validation
            if i % display_rate == 0:
                val_metrics = self.validate()
                self.val_losses.append(val_metrics['total_loss'])
                self.val_act_log_probs.append(val_metrics['act_log_prob'])
                self.val_dist_log_probs.append(val_metrics['dist_log_prob'])

                # Update progress bar
                pbar.set_postfix({
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_metrics['total_loss']
                })

                # Plot
                self._plot_progress()

    def _plot_progress(self):
        """Plot training progress."""
        clear_output(wait=True)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        x_train = np.arange(len(self.losses)) * self.num_minibatches
        x_val = np.arange(len(self.val_losses)) * self.num_minibatches * 1

        # Total loss
        axes[0].plot(x_train, self.losses, color='blue', label='train')
        axes[0].plot(x_val, self.val_losses, color='red', label='val')
        axes[0].set_title('Stage 1 SFT Loss')
        axes[0].legend()

        # Action log prob
        axes[1].plot(x_train, self.act_log_probs, color='blue', label='train')
        axes[1].plot(x_val, self.val_act_log_probs, color='red', label='val')
        axes[1].set_title('Action Log Prob')
        axes[1].legend()

        # Distance log prob
        axes[2].plot(x_train, self.dist_log_probs, color='blue', label='train')
        axes[2].plot(x_val, self.val_dist_log_probs, color='red', label='val')
        axes[2].set_title('Timestep Log Prob')
        axes[2].legend()

        plt.tight_layout()
        plt.show()

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'act_log_probs': self.act_log_probs,
            'dist_log_probs': self.dist_log_probs,
            'val_losses': self.val_losses,
            'val_act_log_probs': self.val_act_log_probs,
            'val_dist_log_probs': self.val_dist_log_probs,
            'step_count': self.step_count
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.losses = checkpoint['losses']
        self.act_log_probs = checkpoint['act_log_probs']
        self.dist_log_probs = checkpoint['dist_log_probs']
        self.val_losses = checkpoint['val_losses']
        self.val_act_log_probs = checkpoint['val_act_log_probs']
        self.val_dist_log_probs = checkpoint['val_dist_log_probs']
        self.step_count = checkpoint['step_count']