import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from moviepy import ImageSequenceClip, display_in_notebook
from typing import List, Tuple, Optional, Dict, Any
import torch
from PIL import Image

from pointmass_timer.envs.pointmass import Point2D
from pointmass_timer.models.timer_networks import TIMERNetworks
from pointmass_timer.data.dataset import NormalizationStats
from pointmass_timer.utils.distance_converter import DistanceConverter


def resize_image_pil(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """使用PIL调整图像大小"""
    pil_img = Image.fromarray(img)
    pil_resized = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return np.array(pil_resized)


def get_distance_plot(distances: np.ndarray, logits: np.ndarray,
                      min_distance: float, max_distance: float,
                      dpi: int = 200, height_inches: int = 5) -> np.ndarray:
    """Create plot of distance predictions."""
    fig, ax = plt.subplots(figsize=(2 * height_inches, height_inches), dpi=dpi)

    # Left subplot - expected steps-to-go
    plt.subplot(1, 2, 1)
    plt.plot(distances, color='blue', linewidth=4)
    plt.ylim(min_distance, max_distance)
    plt.title('E[steps-to-go]', fontsize=18, fontweight='bold')

    ax1 = plt.gca()
    ax1.tick_params(axis='both', which='major', width=2, length=6, labelsize=14)
    ax1.tick_params(axis='both', which='minor', width=1.5, length=4)
    for label in ax1.get_xticklabels() + ax1.get_yticklabels():
        label.set_fontweight('bold')
    ax1.set_xlabel('Episode Step', fontsize=16, fontweight='bold')
    ax1.set_ylabel('E[steps-to-go]', fontsize=16, fontweight='bold')
    for spine in ax1.spines.values():
        spine.set_linewidth(4)

    # Right subplot - probability distribution
    plt.subplot(1, 2, 2)
    probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    bin_edges = np.linspace(min_distance, max_distance, len(probs) + 1, endpoint=True)
    bin_centers = bin_edges[:-1]
    bin_width = (max_distance - min_distance) / len(probs) * 0.8

    plt.bar(bin_centers, probs, width=bin_width, color='blue')
    plt.ylim(0., 1.)
    plt.title('p(steps-to-go) at Curr Frame', fontsize=18, fontweight='bold')

    ax2 = plt.gca()
    ax2.tick_params(axis='both', which='major', width=2, length=6, labelsize=14)
    ax2.tick_params(axis='both', which='minor', width=1.5, length=4)
    for label in ax2.get_xticklabels() + ax2.get_yticklabels():
        label.set_fontweight('bold')
    ax2.set_xlabel('Steps-to-go', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Probability', fontsize=16, fontweight='bold')
    for spine in ax2.spines.values():
        spine.set_linewidth(4)

    plt.tight_layout()

    # Render to numpy array
    canvas = FigureCanvas(fig)
    canvas.draw()

    width, height = fig.get_size_inches() * fig.get_dpi()
    width, height = int(width), int(height)

    rgba_buffer = canvas.buffer_rgba()
    image = np.frombuffer(rgba_buffer, dtype='uint8')
    image = image.reshape(height, width, 4)[:, :, :3]

    plt.close(fig)
    return image


def generate_trajectory_visualization(
        env: Point2D,
        model: TIMERNetworks,
        normalize_stats: NormalizationStats,
        distance_converter: DistanceConverter,
        title: str = '',
        max_distance: float = 140.0,
        device: str = 'cpu',
        return_sub_images: bool = False
) -> List[np.ndarray]:
    """Generate visualization of a trajectory."""
    imgs = []
    all_extras = []

    ts = env.reset()
    t = 0
    succ = env.success()

    imgs.append(env.render(title=title))

    while (not succ) and t < max_distance:
        obs = ts.observation

        # Normalize observation
        norm_obs = normalize_stats.normalize_obs({k: v[None] for k, v in obs.items()})

        # Get model predictions
        with torch.no_grad():
            obs_tensor = torch.cat([
                torch.from_numpy(norm_obs['cur_pos']).float().to(device),
                torch.from_numpy(norm_obs['cur_vel']).float().to(device),
                torch.from_numpy(norm_obs['goal_pos']).float().to(device)
            ], dim=-1)

            outputs = model(obs_tensor)
            norm_act = model.sample_act(outputs.act_dist_params).cpu().numpy()
            dist_logits = outputs.dist_to_succ_dist_params.logits.cpu().numpy()
            # 使用 logits_to_distance
            dist_pred = distance_converter.logits_to_distance(
                torch.from_numpy(dist_logits).float()
            ).cpu().numpy()

        # 确保动作形状正确
        if len(norm_act.shape) > 1:
            norm_act = norm_act[0]

        unnorm_act = normalize_stats.unnormalize_action(norm_act)

        # 确保 unnorm_act 形状正确
        if len(unnorm_act.shape) > 1:
            unnorm_act = unnorm_act.squeeze()

        extras = {
            'pred_dist_to_succ': dist_pred[0] if len(dist_pred.shape) > 0 else dist_pred,
            'dist_logits': dist_logits[0] if len(dist_logits.shape) > 1 else dist_logits
        }
        all_extras.append(extras)

        ts = env.step(unnorm_act)
        imgs.append(env.render(title=title))
        succ = env.success()
        t += 1

    # Add final extras
    if all_extras:
        all_extras.append(all_extras[-1])

    if not all_extras:
        return imgs

    # Create distance plots
    all_dist_preds = np.array([e['pred_dist_to_succ'] for e in all_extras])
    all_logits = np.array([e['dist_logits'] for e in all_extras])

    plot_imgs = []
    for i in range(len(imgs)):
        dist_preds = all_dist_preds[:i + 1]
        logits = all_logits[i]
        plot_img = get_distance_plot(
            dist_preds, logits,
            distance_converter.min_distance,
            distance_converter.max_distance
        )
        plot_imgs.append(plot_img)

    # 确定目标尺寸（使用第一张组合图像的尺寸）
    first_combined = np.concatenate([imgs[0], plot_imgs[0]], axis=1)
    target_h, target_w = first_combined.shape[:2]

    video_imgs = []
    for i, (env_img, plot_img) in enumerate(zip(imgs, plot_imgs)):
        # 组合图像
        combined = np.concatenate([env_img, plot_img], axis=1)

        # 如果尺寸不一致，使用PIL调整大小
        if combined.shape[:2] != (target_h, target_w):
            combined = resize_image_pil(combined, target_h, target_w)

        video_imgs.append(combined)

    if return_sub_images:
        return video_imgs, (imgs, plot_imgs)
    return video_imgs


def evaluate_policy(
        env: Point2D,
        model: TIMERNetworks,
        normalize_stats: NormalizationStats,
        num_episodes: int,
        max_distance: float = 140.0,
        device: str = 'cpu'
) -> Dict[str, float]:
    """Evaluate policy performance."""
    stats = []

    for _ in range(num_episodes):
        timesteps = []
        ts = env.reset()
        ts = ts._replace(reward=0.0)
        timesteps.append(ts)

        while (not env.success()) and len(timesteps) < max_distance:
            obs = ts.observation

            # Normalize observation
            norm_obs = normalize_stats.normalize_obs({k: v[None] for k, v in obs.items()})

            # Get action from model
            with torch.no_grad():
                obs_tensor = torch.cat([
                    torch.from_numpy(norm_obs['cur_pos']).float().to(device),
                    torch.from_numpy(norm_obs['cur_vel']).float().to(device),
                    torch.from_numpy(norm_obs['goal_pos']).float().to(device)
                ], dim=-1)

                outputs = model(obs_tensor)
                norm_act = model.sample_act(outputs.act_dist_params).cpu().numpy()

            # 确保动作形状正确
            if len(norm_act.shape) > 1:
                norm_act = norm_act[0]

            unnorm_act = normalize_stats.unnormalize_action(norm_act)

            # 确保 unnorm_act 形状正确
            if len(unnorm_act.shape) > 1:
                unnorm_act = unnorm_act.squeeze()

            ts = env.step(unnorm_act)
            timesteps.append(ts)

        stats.append({
            'success': env.success(),
            'return': sum(x.reward for x in timesteps),
            'len': len(timesteps)
        })

    # Aggregate stats
    aggregated = {
        'success_rate': np.mean([s['success'] for s in stats]),
        'return_mean': np.mean([s['return'] for s in stats]),
        'return_std': np.std([s['return'] for s in stats]),
        'len_mean': np.mean([s['len'] for s in stats]),
        'len_std': np.std([s['len'] for s in stats]),
        'max_len': np.max([s['len'] for s in stats]),
        'min_len': np.min([s['len'] for s in stats])
    }

    return aggregated


def create_figure_grid(
        env: Point2D,
        model: TIMERNetworks,
        normalize_stats: NormalizationStats,
        distance_converter: DistanceConverter,
        num_episodes: int = 10,
        device: str = 'cpu'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create figure grid for paper."""
    sft_env_imgs = []

    for _ in range(num_episodes):
        ts = env.reset()
        points = [ts.observation['cur_pos']]
        goal_pos = ts.observation['goal_pos']

        while not env.success():
            obs = ts.observation

            # Normalize observation
            norm_obs = normalize_stats.normalize_obs({k: v[None] for k, v in obs.items()})

            # Get action from model
            with torch.no_grad():
                obs_tensor = torch.cat([
                    torch.from_numpy(norm_obs['cur_pos']).float().to(device),
                    torch.from_numpy(norm_obs['cur_vel']).float().to(device),
                    torch.from_numpy(norm_obs['goal_pos']).float().to(device)
                ], dim=-1)

                outputs = model(obs_tensor)
                norm_act = model.sample_act(outputs.act_dist_params).cpu().numpy()

            # 确保动作形状正确
            if len(norm_act.shape) > 1:
                norm_act = norm_act[0]

            unnorm_act = normalize_stats.unnormalize_action(norm_act)

            # 确保 unnorm_act 形状正确
            if len(unnorm_act.shape) > 1:
                unnorm_act = unnorm_act.squeeze()

            ts = env.step(unnorm_act)
            points.append(ts.observation['cur_pos'])

        # Render final frame
        img = env.render(title='', points=np.array(points), goal_pos=goal_pos)
        sft_env_imgs.append(img)

    return np.array(sft_env_imgs), np.array(sft_env_imgs), np.array(sft_env_imgs)