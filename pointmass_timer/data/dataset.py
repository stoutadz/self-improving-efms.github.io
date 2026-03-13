import numpy as np
from typing import List, Tuple, Dict, Any, NamedTuple, Optional
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import os

from pointmass_timer.envs.pointmass import Point2D, pd_controller

NestedArray = Any


class DataTuple(NamedTuple):
    """Data tuple for transitions."""
    observation: Dict[str, np.ndarray]
    action: np.ndarray
    time_to_success: np.ndarray
    reward: np.ndarray
    discount: np.ndarray
    next_observation: Dict[str, np.ndarray]


class REINFORCETuple(NamedTuple):
    """Data tuple for REINFORCE training."""
    observation: Dict[str, np.ndarray]
    action: np.ndarray
    weight: np.ndarray


@dataclass
class NormalizationStats:
    """Normalization statistics."""
    cur_pos_mean: np.ndarray
    cur_pos_std: np.ndarray
    cur_vel_mean: np.ndarray
    cur_vel_std: np.ndarray
    act_mean: np.ndarray
    act_std: np.ndarray

    def normalize_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Normalize observation."""
        return {
            'cur_pos': (obs['cur_pos'] - self.cur_pos_mean) / (self.cur_pos_std + 1e-8),
            'cur_vel': (obs['cur_vel'] - self.cur_vel_mean) / (self.cur_vel_std + 1e-8),
            'goal_pos': (obs['goal_pos'] - self.cur_pos_mean) / (self.cur_pos_std + 1e-8)
        }

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        """Normalize action."""
        return (action - self.act_mean) / (self.act_std + 1e-8)

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        """Unnormalize action."""
        # 确保 action 是正确形状
        if len(action.shape) == 1:
            # 如果是 (2,)，保持形状
            return action * self.act_std.flatten() + self.act_mean.flatten()
        else:
            # 如果有batch维度，返回batch形状
            return action * self.act_std + self.act_mean

    @classmethod
    def from_data(cls, all_tuples: DataTuple):
        """Create normalization stats from pointmass_timer.data."""
        return cls(
            cur_pos_mean=np.mean(all_tuples.observation['cur_pos'], axis=0, keepdims=True),
            cur_pos_std=np.std(all_tuples.observation['cur_pos'], axis=0, keepdims=True),
            cur_vel_mean=np.mean(all_tuples.observation['cur_vel'], axis=0, keepdims=True),
            cur_vel_std=np.std(all_tuples.observation['cur_vel'], axis=0, keepdims=True),
            act_mean=np.mean(all_tuples.action, axis=0, keepdims=True),
            act_std=np.std(all_tuples.action, axis=0, keepdims=True)
        )


class PointMassDataset(Dataset):
    """PyTorch Dataset for PointMass data."""

    def __init__(self, data_tuples: DataTuple, normalize_stats: Optional[NormalizationStats] = None):
        self.obs_cur_pos = torch.from_numpy(data_tuples.observation['cur_pos']).float()
        self.obs_cur_vel = torch.from_numpy(data_tuples.observation['cur_vel']).float()
        self.obs_goal_pos = torch.from_numpy(data_tuples.observation['goal_pos']).float()
        self.action = torch.from_numpy(data_tuples.action).float()
        self.time_to_success = torch.from_numpy(data_tuples.time_to_success).float()
        self.reward = torch.from_numpy(data_tuples.reward).float()
        self.discount = torch.from_numpy(data_tuples.discount).float()

        if data_tuples.next_observation is not None:
            self.next_obs_cur_pos = torch.from_numpy(data_tuples.next_observation['cur_pos']).float()
            self.next_obs_cur_vel = torch.from_numpy(data_tuples.next_observation['cur_vel']).float()
            self.next_obs_goal_pos = torch.from_numpy(data_tuples.next_observation['goal_pos']).float()
        else:
            self.next_obs_cur_pos = self.next_obs_cur_vel = self.next_obs_goal_pos = None

        self.normalize_stats = normalize_stats

    def __len__(self):
        return len(self.obs_cur_pos)

    def __getitem__(self, idx):
        obs = {
            'cur_pos': self.obs_cur_pos[idx],
            'cur_vel': self.obs_cur_vel[idx],
            'goal_pos': self.obs_goal_pos[idx]
        }

        if self.next_obs_cur_pos is not None:
            next_obs = {
                'cur_pos': self.next_obs_cur_pos[idx],
                'cur_vel': self.next_obs_cur_vel[idx],
                'goal_pos': self.next_obs_goal_pos[idx]
            }
        else:
            next_obs = obs

        return {
            'observation': obs,
            'action': self.action[idx],
            'time_to_success': self.time_to_success[idx],
            'reward': self.reward[idx],
            'discount': self.discount[idx],
            'next_observation': next_obs
        }


def generate_dataset(num_episodes: int = 10000,
                     num_waypoints_per_episode: int = 5,
                     episode_len_discard_thresh: int = 10) -> Tuple[List[DataTuple], DataTuple]:
    """Generate dataset using PD controller with waypoints."""
    env = Point2D()
    episodes = []

    while len(episodes) < num_episodes:
        traj = []
        ts = env.reset()
        cur_obs = ts.observation
        succ = env.success()

        waypoint_idx = 0
        if num_waypoints_per_episode == 0:
            cur_waypoint = cur_obs['goal_pos']
        else:
            cur_waypoint = env.sample_goal()
        waypoint_succ = env.success(waypoint=cur_waypoint)

        while not succ:
            if waypoint_succ:
                waypoint_idx += 1
                waypoint_idx = min(waypoint_idx, num_waypoints_per_episode)
                if waypoint_idx == num_waypoints_per_episode:
                    cur_waypoint = cur_obs['goal_pos']
                else:
                    cur_waypoint = env.sample_goal()

            act = pd_controller(cur_obs['cur_pos'], cur_obs['cur_vel'], cur_waypoint)
            ts = env.step(act)
            next_obs = ts.observation

            data_tuple = DataTuple(
                observation=cur_obs.copy(),
                action=act.copy(),
                time_to_success=np.array(0., dtype=np.float32),
                reward=np.array(ts.reward if ts.reward is not None else 0., dtype=np.float32),
                discount=np.array(1., dtype=np.float32),
                next_observation=next_obs.copy()
            )
            traj.append(data_tuple)

            cur_obs = next_obs
            succ = env.success()
            waypoint_succ = env.success(waypoint=cur_waypoint)

        # Add last timestep
        act = pd_controller(cur_obs['cur_pos'], cur_obs['cur_vel'], cur_waypoint)
        data_tuple = DataTuple(
            observation=cur_obs.copy(),
            action=act.copy(),
            time_to_success=np.array(0., dtype=np.float32),
            reward=np.array(ts.reward if ts.reward is not None else 0., dtype=np.float32),
            discount=np.array(0., dtype=np.float32),
            next_observation=cur_obs.copy()
        )
        traj.append(data_tuple)

        # Discard if too short
        if len(traj) < episode_len_discard_thresh:
            continue

        # Stack trajectory arrays
        new_traj = DataTuple(
            observation={
                'cur_pos': np.stack([t.observation['cur_pos'] for t in traj], dtype=np.float32),
                'cur_vel': np.stack([t.observation['cur_vel'] for t in traj], dtype=np.float32),
                'goal_pos': np.stack([t.observation['goal_pos'] for t in traj], dtype=np.float32)
            },
            action=np.stack([t.action for t in traj], dtype=np.float32),
            time_to_success=np.arange(len(traj) - 1, -1, -1, dtype=np.float32),
            reward=np.stack([t.reward for t in traj], dtype=np.float32),
            discount=np.stack([t.discount for t in traj], dtype=np.float32),
            next_observation={
                'cur_pos': np.stack([t.next_observation['cur_pos'] for t in traj], dtype=np.float32),
                'cur_vel': np.stack([t.next_observation['cur_vel'] for t in traj], dtype=np.float32),
                'goal_pos': np.stack([t.next_observation['goal_pos'] for t in traj], dtype=np.float32)
            }
        )
        episodes.append(new_traj)

    # Concatenate all trajectories
    all_tuples = DataTuple(
        observation={
            'cur_pos': np.concatenate([ep.observation['cur_pos'] for ep in episodes], dtype=np.float32),
            'cur_vel': np.concatenate([ep.observation['cur_vel'] for ep in episodes], dtype=np.float32),
            'goal_pos': np.concatenate([ep.observation['goal_pos'] for ep in episodes], dtype=np.float32)
        },
        action=np.concatenate([ep.action for ep in episodes], dtype=np.float32),
        time_to_success=np.concatenate([ep.time_to_success for ep in episodes], dtype=np.float32),
        reward=np.concatenate([ep.reward for ep in episodes], dtype=np.float32),
        discount=np.concatenate([ep.discount for ep in episodes], dtype=np.float32),
        next_observation={
            'cur_pos': np.concatenate([ep.next_observation['cur_pos'] for ep in episodes], dtype=np.float32),
            'cur_vel': np.concatenate([ep.next_observation['cur_vel'] for ep in episodes], dtype=np.float32),
            'goal_pos': np.concatenate([ep.next_observation['goal_pos'] for ep in episodes], dtype=np.float32)
        }
    )

    return episodes, all_tuples


def save_dataset(episodes, all_tuples, save_path='pointmass_dataset.pkl'):
    """Save dataset to file."""
    head, tail = os.path.splitext(save_path)
    with open(f'{head}_trajs{tail}', 'wb') as fp:
        pickle.dump(episodes, fp)
    with open(f'{head}_tuples{tail}', 'wb') as fp:
        pickle.dump(all_tuples, fp)


def load_dataset(load_path='pointmass_dataset.pkl'):
    """Load dataset from file."""
    head, tail = os.path.splitext(load_path)
    with open(f'{head}_trajs{tail}', 'rb') as fp:
        episodes = pickle.load(fp)
    with open(f'{head}_tuples{tail}', 'rb') as fp:
        all_tuples = pickle.load(fp)
    return episodes, all_tuples


def generate_reinforce_dataset(env, model, normalize_stats, num_steps, gamma,
                               max_distance, device='cpu'):
    """Generate dataset for REINFORCE training."""
    total_steps = 0
    data_tuples = []
    data_stats = []

    while total_steps < num_steps:
        traj_obs = []
        traj_acts = []
        traj_dist_preds = []

        episode_steps = 0
        episode_return = 0.0
        ts = env.reset()
        cur_obs = ts.observation
        traj_obs.append(cur_obs)

        while (not env.success()) and episode_steps < max_distance:
            # Normalize observation
            norm_obs = normalize_stats.normalize_obs({k: v[None] for k, v in cur_obs.items()})

            # Get action from model
            with torch.no_grad():
                obs_tensor = torch.cat([
                    torch.from_numpy(norm_obs['cur_pos']).float().to(device),
                    torch.from_numpy(norm_obs['cur_vel']).float().to(device),
                    torch.from_numpy(norm_obs['goal_pos']).float().to(device)
                ], dim=-1)

                # 获取网络输出
                outputs = model(obs_tensor)

                # 创建动作分布并采样
                act_dist = model.get_act_dist(outputs.act_dist_params)
                norm_act = act_dist.sample().cpu().numpy()  # shape: (1, 2)

                # 获取距离预测
                dist_logits = outputs.dist_to_succ_dist_params.logits
                dist_pred = model.distance_converter.logits_to_distance(dist_logits).cpu().numpy()  # shape: (1,)

            # 修复：去掉batch维度
            norm_act = norm_act.squeeze()  # (2,)
            dist_pred = dist_pred.squeeze()  # scalar

            # 重要：先 squeeze，然后 unnormalize，再确保形状正确
            unnorm_act = normalize_stats.unnormalize_action(norm_act)

            # 确保 unnorm_act 是 (2,) 形状
            if len(unnorm_act.shape) > 1:
                unnorm_act = unnorm_act.squeeze()
            elif len(unnorm_act.shape) == 1 and unnorm_act.shape[0] == 2:
                pass  # 已经是正确形状
            else:
                unnorm_act = unnorm_act.reshape(2)

            traj_acts.append(norm_act)  # 保存归一化的动作 (2,)
            traj_dist_preds.append(dist_pred)  # scalar

            ts = env.step(unnorm_act)  # 现在应该是 (2,)
            episode_return += ts.reward
            cur_obs = ts.observation
            traj_obs.append(cur_obs)

            episode_steps += 1

        if episode_steps < 1:
            continue

        data_stats.append({
            'success': env.success(),
            'return': episode_return,
            'len': episode_steps
        })

        total_steps += len(traj_acts)

        # Get final prediction
        with torch.no_grad():
            norm_obs = normalize_stats.normalize_obs({k: v[None] for k, v in cur_obs.items()})
            obs_tensor = torch.cat([
                torch.from_numpy(norm_obs['cur_pos']).float().to(device),
                torch.from_numpy(norm_obs['cur_vel']).float().to(device),
                torch.from_numpy(norm_obs['goal_pos']).float().to(device)
            ], dim=-1)
            outputs = model(obs_tensor)
            dist_logits = outputs.dist_to_succ_dist_params.logits
            dist_pred = model.distance_converter.logits_to_distance(dist_logits).cpu().numpy()
        traj_dist_preds.append(dist_pred.squeeze())

        # Stack trajectory data
        traj_obs_stacked = {
            'cur_pos': np.stack([o['cur_pos'] for o in traj_obs]),
            'cur_vel': np.stack([o['cur_vel'] for o in traj_obs]),
            'goal_pos': np.stack([o['goal_pos'] for o in traj_obs])
        }
        traj_acts_stacked = np.stack(traj_acts)  # (seq_len, 2)
        traj_dist_preds_stacked = np.stack(traj_dist_preds)  # (seq_len+1,)

        # Compute REINFORCE weights
        rews = -1.0 * (traj_dist_preds_stacked[1:] - traj_dist_preds_stacked[:-1])
        weights = []
        temp = 0.0
        for i in range(rews.shape[0] - 1, -1, -1):
            weights.append(rews[i] + gamma * temp)
            temp = weights[-1]
        weights = np.array(weights[::-1], dtype=np.float32)

        traj_tuples = REINFORCETuple(
            observation={k: v[:-1] for k, v in traj_obs_stacked.items()},
            action=traj_acts_stacked,
            weight=weights
        )
        data_tuples.append(traj_tuples)

    # Concatenate all data
    all_data = REINFORCETuple(
        observation={
            'cur_pos': np.concatenate([d.observation['cur_pos'] for d in data_tuples]),
            'cur_vel': np.concatenate([d.observation['cur_vel'] for d in data_tuples]),
            'goal_pos': np.concatenate([d.observation['goal_pos'] for d in data_tuples])
        },
        action=np.concatenate([d.action for d in data_tuples]),
        weight=np.concatenate([d.weight for d in data_tuples])
    )

    stats = {
        'success': np.array([s['success'] for s in data_stats]),
        'return': np.array([s['return'] for s in data_stats]),
        'len': np.array([s['len'] for s in data_stats])
    }

    return all_data, stats