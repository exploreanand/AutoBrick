import gymnasium as gym
from gymnasium import spaces
import numpy as np

class LegoEnv(gym.Env):
    metadata = {"render_modes": ["console"]}

    def __init__(self, grid_size=(5, 5, 5), render_mode="console"):
        super().__init__()
        self.grid_size = grid_size
        self.render_mode = render_mode
        self.initial_inventory = {"1x1_brick": 10}
        
        # Action Space: X, Y, Z coordinates
        self.action_space = spaces.MultiDiscrete(
            [grid_size[0], grid_size[1], grid_size[2]]
        )

        # Observation Space (State): 3D binary array
        self.observation_space = spaces.Box(
            low=0, high=1, 
            shape=self.grid_size, 
            dtype=np.int8
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.zeros(self.grid_size, dtype=np.int8)
        self.inventory = self.initial_inventory.copy()
        self.total_placed = 0
        return self.state, {}

    def step(self, action):
        x, y, z = action
        reward = 0
        terminated = False
        info = {}

        if self.state[x, y, z] == 1:
            reward = -10.0  # Penalty for collision
            terminated = True
            info["reason"] = "Collision"
            return self.state, reward, terminated, False, info

        if self.inventory["1x1_brick"] <= 0:
            reward = -5.0
            terminated = True
            info["reason"] = "Out of inventory"
            return self.state, reward, terminated, False, info

        # Valid Placement
        self.state[x, y, z] = 1
        self.inventory["1x1_brick"] -= 1
        self.total_placed += 1
        reward = 1.0 
        
        if self.inventory["1x1_brick"] == 0:
            reward += 50.0  # Goal reached
            terminated = True
            info["reason"] = "Construction Complete"

        return self.state, reward, terminated, False, info