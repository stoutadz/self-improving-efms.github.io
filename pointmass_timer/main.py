#!/usr/bin/env python3
"""
PointMass TIMER Training Script
Converted from JAX to PyTorch
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from moviepy import ImageSequenceClip, display_in_notebook
from IPython.display import clear_output
import time
from typing import Dict, Any, Optional

from pointmass_timer.envs.pointmass import Point2D, pd_controller
from pointmass_timer.data.dataset import (
    generate_dataset, save_dataset, load_dataset,
    PointMassDataset, NormalizationStats, DataTuple  # 添加 DataTuple 到这里
)
from pointmass_timer.models.timer_networks import build_timer_networks
from pointmass_timer.utils.distance_converter import DistanceConverter
from pointmass_timer.training.stage1_sft import Stage1Trainer
from pointmass_timer.training.stage2_reinforce import Stage2Trainer
from pointmass_timer.utils.visualization import (
    generate_trajectory_visualization,
    evaluate_policy,
    create_figure_grid
)


def parse_args():
    parser = argparse.ArgumentParser(description='PointMass TIMER Training')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['generate', 'stage1', 'stage2', 'all', 'visualize'],
                        default='all', help='Mode to run')
    parser.add_argument('--data_path', type=str, default='pointmass_dataset.pkl',
                        help='Path to dataset')
    parser.add_argument('--checkpoint_stage1', type=str, default='checkpoints/stage1.pt',
                        help='Path to stage1 checkpoint')
    parser.add_argument('--checkpoint_stage2', type=str, default='checkpoints/stage2.pt',
                        help='Path to stage2 checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    return args, config


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main_generate(config, args):
    """Generate dataset."""
    print("=" * 50)
    print("Generating Dataset")
    print("=" * 50)

    data_config = config['data']
    episodes, all_tuples = generate_dataset(
        num_episodes=data_config['num_episodes'],
        num_waypoints_per_episode=data_config['num_waypoints_per_episode'],
        episode_len_discard_thresh=data_config['episode_len_discard_thresh']
    )

    save_dataset(episodes, all_tuples, args.data_path)
    print(f"Dataset saved to {args.data_path}")

    # Plot episode length histogram
    episode_lens = np.array([ep.observation['cur_pos'].shape[0] for ep in episodes])
    plt.figure()
    plt.hist(episode_lens, bins=30)
    plt.title('Histogram of Episode Lengths')
    plt.savefig('episode_lengths.png')
    plt.show()

    return episodes, all_tuples


def main_stage1(config, args, all_tuples):
    """Run Stage 1: Supervised Fine-Tuning."""
    print("=" * 50)
    print("Stage 1: Supervised Fine-Tuning")
    print("=" * 50)

    # Create normalization stats
    normalize_stats = NormalizationStats.from_data(all_tuples)

    # Create distance converter
    dist_config = config['distance']
    distance_converter = DistanceConverter(
        min_distance=dist_config['min_distance'],
        max_distance=dist_config['max_distance'],
        num_bins=dist_config['num_bins']
    )

    # Create datasets
    data_config = config['data']
    train_ratio = data_config['train_ratio']
    total_size = len(all_tuples.observation['cur_pos'])
    train_size = int(total_size * train_ratio)

    # Normalize data
    normalized_obs = normalize_stats.normalize_obs(all_tuples.observation)
    normalized_action = normalize_stats.normalize_action(all_tuples.action)

    # Split into train/val
    train_data = DataTuple(  # 现在 DataTuple 已经定义了
        observation={k: v[:train_size] for k, v in normalized_obs.items()},
        action=normalized_action[:train_size],
        time_to_success=all_tuples.time_to_success[:train_size],
        reward=all_tuples.reward[:train_size],
        discount=all_tuples.discount[:train_size],
        next_observation={k: v[:train_size] for k, v in all_tuples.next_observation.items()}
    )

    val_data = DataTuple(
        observation={k: v[train_size:] for k, v in normalized_obs.items()},
        action=normalized_action[train_size:],
        time_to_success=all_tuples.time_to_success[train_size:],
        reward=all_tuples.reward[train_size:],
        discount=all_tuples.discount[train_size:],
        next_observation={k: v[train_size:] for k, v in all_tuples.next_observation.items()}
    )

    train_dataset = PointMassDataset(train_data)
    val_dataset = PointMassDataset(val_data)

    # Create model
    model_config = config['model']
    model = build_timer_networks(
        layer_sizes=model_config['layer_sizes'],
        action_dim=model_config['action_dim'],
        num_distance_bins=model_config['num_distance_bins'],
        min_act_scale=model_config.get('min_act_scale', 0.01)
    )

    # Create trainer
    train_config = config['training']
    trainer = Stage1Trainer(
        model=model,
        distance_converter=distance_converter,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        learning_rate=train_config['learning_rate'],
        global_minibatch_size=train_config['global_minibatch_size'],
        num_minibatches=train_config['num_minibatches'],
        global_norm_clip=train_config['global_norm_clip'],
        device=args.device
    )

    # Train
    trainer.train(
        num_steps=train_config['stage1_num_steps'],
        display_rate=1
    )

    # Save checkpoint
    os.makedirs(os.path.dirname(args.checkpoint_stage1), exist_ok=True)
    trainer.save_checkpoint(args.checkpoint_stage1)
    print(f"Stage 1 checkpoint saved to {args.checkpoint_stage1}")

    return model, normalize_stats, distance_converter


def main_stage2(config, args, model, normalize_stats, distance_converter):
    """Run Stage 2: Self-Improvement with REINFORCE."""
    print("=" * 50)
    print("Stage 2: Self-Improvement with REINFORCE")
    print("=" * 50)

    # Create environment
    env_config = config['env']
    env = Point2D(
        bounds_x=env_config['bounds_x'],
        bounds_y=env_config['bounds_y'],
        success_radius=env_config['success_radius'],
        physics_substeps=env_config['physics_substeps']
    )

    # Create trainer
    train_config = config['training']
    trainer = Stage2Trainer(
        model=model,
        distance_converter=distance_converter,
        normalize_stats=normalize_stats,
        env=env,
        learning_rate=train_config['learning_rate'],
        global_minibatch_size=train_config.get('stage2_global_minibatch_size',
                                               train_config['global_minibatch_size'] // 4),
        global_batch_size=train_config['stage2_global_batch_size'],
        gamma=train_config['gamma'],
        max_distance=config['distance']['max_distance'],
        global_norm_clip=train_config['global_norm_clip'],
        device=args.device
    )

    # Load stage1 checkpoint if provided
    if os.path.exists(args.checkpoint_stage1):
        trainer.load_checkpoint(args.checkpoint_stage1)
        print(f"Loaded Stage 1 checkpoint from {args.checkpoint_stage1}")

    # Train
    trainer.train(num_steps=train_config['stage2_num_steps'])

    # Save checkpoint
    os.makedirs(os.path.dirname(args.checkpoint_stage2), exist_ok=True)
    trainer.save_checkpoint(args.checkpoint_stage2)
    print(f"Stage 2 checkpoint saved to {args.checkpoint_stage2}")

    return trainer

def main_visualize(config, args, model, normalize_stats, distance_converter):
    """Visualize trained policies."""
    print("=" * 50)
    print("Visualizing Trained Policies")
    print("=" * 50)

    # Create environment
    env_config = config['env']
    env = Point2D(
        bounds_x=env_config['bounds_x'],
        bounds_y=env_config['bounds_y'],
        success_radius=env_config['success_radius'],
        physics_substeps=env_config['physics_substeps']
    )

    # Evaluate policy
    print("\nEvaluating policy...")
    stats = evaluate_policy(
        env=env,
        model=model,
        normalize_stats=normalize_stats,
        num_episodes=25,
        max_distance=config['distance']['max_distance'],
        device=args.device
    )

    print(f"Success Rate: {stats['success_rate']:.2f}")
    print(f"Returns: {stats['return_mean']:.2f} +/- {stats['return_std']:.2f}")
    print(f"Episode Lengths: {stats['len_mean']:.2f} +/- {stats['len_std']:.2f}")
    print(f"Max Episode Length: {stats['max_len']}")
    print(f"Min Episode Length: {stats['min_len']}")

    # 为每个轨迹单独创建视频
    print("\nGenerating trajectory visualizations...")
    num_trajs = 5

    for i in range(num_trajs):
        print(f"  Trajectory {i + 1}/{num_trajs}")
        traj_imgs = generate_trajectory_visualization(
            env=env,
            model=model,
            normalize_stats=normalize_stats,
            distance_converter=distance_converter,
            title=f'Policy Trajectory {i + 1}',
            max_distance=config['distance']['max_distance'],
            device=args.device
        )

        print(f"    Frames: {len(traj_imgs)}")

        # 为每个轨迹单独创建视频文件
        clip = ImageSequenceClip(traj_imgs, fps=config['visualization']['fps'])
        filename = f'trajectory_{i + 1}.mp4'
        clip.write_videofile(filename)
        print(f"    Saved {filename}")

    print("\nAll trajectories saved as separate videos!")

def main():
    """Main entry point."""
    args, config = parse_args()
    set_seed(args.seed)

    print(f"Using device: {args.device}")

    # Generate dataset if needed
    episodes, all_tuples = None, None
    if args.mode in ['generate', 'all']:
        episodes, all_tuples = main_generate(config, args)
    elif args.mode in ['stage1', 'stage2', 'visualize']:
        # Load existing dataset
        try:
            episodes, all_tuples = load_dataset(args.data_path)
            print(f"Loaded dataset from {args.data_path}")
        except:
            print(f"Could not load dataset from {args.data_path}, generating new one...")
            episodes, all_tuples = main_generate(config, args)

    # Stage 1
    model, normalize_stats, distance_converter = None, None, None
    if args.mode in ['stage1', 'all'] and all_tuples is not None:
        model, normalize_stats, distance_converter = main_stage1(config, args, all_tuples)

    # Load model if not trained in this run
    if model is None and os.path.exists(args.checkpoint_stage1):
        print(f"Loading Stage 1 checkpoint from {args.checkpoint_stage1}")
        model_config = config['model']
        model = build_timer_networks(
            layer_sizes=model_config['layer_sizes'],
            action_dim=model_config['action_dim'],
            num_distance_bins=model_config['num_distance_bins'],
            min_act_scale=model_config.get('min_act_scale', 0.01)
        )
        checkpoint = torch.load(args.checkpoint_stage1, map_location=args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(args.device)

        # Recreate normalization stats from data if needed
        if normalize_stats is None and all_tuples is not None:
            normalize_stats = NormalizationStats.from_data(all_tuples)

        # Recreate distance converter
        dist_config = config['distance']
        distance_converter = DistanceConverter(
            min_distance=dist_config['min_distance'],
            max_distance=dist_config['max_distance'],
            num_bins=dist_config['num_bins']
        )

    # Stage 2
    if args.mode in ['stage2', 'all'] and model is not None and normalize_stats is not None:
        trainer = main_stage2(config, args, model, normalize_stats, distance_converter)

    # Visualization
    if args.mode in ['visualize', 'all'] and model is not None:
        main_visualize(config, args, model, normalize_stats, distance_converter)

    print("\nDone!")


if __name__ == '__main__':
    main()