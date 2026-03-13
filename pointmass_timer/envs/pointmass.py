import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from typing import Optional, List, Dict, Any
import dm_env
from dm_env import specs


class Point2D(dm_env.Environment):
    """2D Point Mass Environment."""

    def __init__(self, bounds_x=None, bounds_y=None, success_radius=0.15, physics_substeps=10):
        self.BOUNDS_X = np.array(bounds_x if bounds_x is not None else [-1., 1.], dtype=np.float32)
        self.BOUNDS_Y = np.array(bounds_y if bounds_y is not None else [-1., 1.], dtype=np.float32)
        self._success_radius = success_radius
        self._physics_substeps = physics_substeps

        self._cur_pos = np.zeros(2, dtype=np.float32)
        self._goal_pos = np.zeros(2, dtype=np.float32)
        self._cur_vel = np.zeros(2, dtype=np.float32)
        self._cur_episode_traj = []

        self.DPI = 200
        self.RENDER_HEIGHT_INCHES = 5

    def sample_goal(self):
        border_x = (self.BOUNDS_X[1] - self.BOUNDS_X[0]) * 0.05
        border_y = (self.BOUNDS_Y[1] - self.BOUNDS_Y[0]) * 0.05
        goal_x = np.random.uniform(self.BOUNDS_X[0] + border_x, self.BOUNDS_X[1] - border_x)
        goal_y = np.random.uniform(self.BOUNDS_Y[0] + border_y, self.BOUNDS_Y[1] - border_y)
        return np.array([goal_x, goal_y], dtype=np.float32)

    def set_goal(self, goal_pos):
        self._goal_pos = goal_pos

    def reset(self):
        self._goal_pos = self.sample_goal()
        cur_x = np.random.uniform(self.BOUNDS_X[0], self.BOUNDS_X[1])
        cur_y = np.random.uniform(self.BOUNDS_Y[0], self.BOUNDS_Y[1])
        self._cur_pos = np.array([cur_x, cur_y], dtype=np.float32)
        self._cur_vel = np.zeros(2, dtype=np.float32)

        obs = {
            'cur_pos': self._cur_pos.copy(),
            'cur_vel': self._cur_vel.copy(),
            'goal_pos': self._goal_pos.copy()
        }

        ts = dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST,
            reward=None,
            discount=None,
            observation=obs
        )

        self._cur_episode_traj = [self._cur_pos.copy()]
        return ts

    def step(self, action):
        for _ in range(self._physics_substeps):
            self._cur_vel += action
            self._cur_pos += self._cur_vel

        obs = {
            'cur_pos': self._cur_pos.copy(),
            'cur_vel': self._cur_vel.copy(),
            'goal_pos': self._goal_pos.copy()
        }

        if self.success():
            step_type = dm_env.StepType.LAST
        else:
            step_type = dm_env.StepType.MID

        ts = dm_env.TimeStep(
            step_type=step_type,
            reward=-1.0 * np.linalg.norm(self._cur_pos - self._goal_pos),
            discount=1.0,
            observation=obs
        )

        self._cur_episode_traj.append(self._cur_pos.copy())
        return ts

    def success(self, waypoint: Optional[np.ndarray] = None):
        goal_pos = waypoint if waypoint is not None else self._goal_pos
        return np.linalg.norm(self._cur_pos - goal_pos) < self._success_radius

    def observation_spec(self):
        return {
            'cur_pos': specs.Array((2,), dtype=np.float32),
            'cur_vel': specs.Array((2,), dtype=np.float32),
            'goal_pos': specs.Array((2,), dtype=np.float32)
        }

    def action_spec(self):
        return specs.Array((2,), dtype=np.float32)

    def render(self, title: str = '', points: Optional[np.ndarray] = None,
               goal_pos: Optional[np.ndarray] = None):
        fig, ax = plt.subplots(
            figsize=(self.RENDER_HEIGHT_INCHES, self.RENDER_HEIGHT_INCHES),
            dpi=self.DPI
        )
        ax.set_xlim(self.BOUNDS_X[0], self.BOUNDS_X[1])
        ax.set_ylim(self.BOUNDS_Y[0], self.BOUNDS_Y[1])
        ax.set_aspect('equal')

        if points is None:
            points = np.array(self._cur_episode_traj)
            cur_pos = self._cur_pos
        else:
            cur_pos = points[-1]

        if goal_pos is None:
            goal_pos = self._goal_pos

        ax.plot(points[:, 0], points[:, 1], marker='.', color='blue',
                markersize=16, linewidth=4)
        ax.scatter(goal_pos[0], goal_pos[1], marker='*', s=200,
                   color='orange', linewidths=8)
        ax.scatter(cur_pos[0], cur_pos[1], marker='o', s=100,
                   color='red', linewidths=8)

        # Add success radius circle
        circle = patches.Circle(
            (goal_pos[0], goal_pos[1]),
            self._success_radius,
            edgecolor='green',
            linestyle='--',
            linewidth=4,
            fill=False
        )
        ax.add_patch(circle)

        # Make axes lines thicker
        for spine in ax.spines.values():
            spine.set_linewidth(4)

        if title:
            ax.set_title(title, fontsize=18, fontweight='bold')

        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()

        # Convert to numpy array
        canvas = FigureCanvas(fig)
        canvas.draw()

        width, height = fig.get_size_inches() * fig.get_dpi()
        width, height = int(width), int(height)

        rgba_buffer = canvas.buffer_rgba()
        image = np.frombuffer(rgba_buffer, dtype='uint8')
        image = image.reshape(height, width, 4)[:, :, :3]

        plt.close(fig)
        return image


def pd_controller(cur_pos, cur_vel, goal_pos, Kp=0.0002, Kd=0.0125):
    """PD controller for data generation."""
    act = Kp * (goal_pos - cur_pos) + Kd * (-1.0 * cur_vel)
    return act