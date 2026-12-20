"""
agent.py - Replay buffer, MLP Q-network, DQN / Double DQN agents, and baselines.

Implements PRD section 4.E:
  * Network (MLP): Linear(11, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 3)
  * Adam (lr = 1e-3), Smooth L1 (Huber) loss
  * Experience replay (50,000), batch_size = 64
  * Target network with hard update every 500 gradient steps
  * Epsilon-greedy decay 1.0 -> 0.01 (decay = 0.995 per episode)
  * Standard DQN and Double DQN (action selection by policy net, evaluation by target net)

Also contains the non-learning baseline used for comparison:
  * RuleBasedAgent   - static hand-crafted heuristic (jump / duck thresholds)
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import env as dino_env


# ---------------------------------------------------------------------------
# Experience replay
# ---------------------------------------------------------------------------
class ReplayBuffer:
    """Fixed-capacity circular replay buffer backed by numpy arrays."""

    def __init__(self, capacity=50_000, state_dim=dino_env.STATE_DIM):
        self.capacity = int(capacity)
        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def __len__(self):
        return self.size

    def push(self, state, action, reward, next_state, done):
        i = self.ptr
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=int(batch_size))
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


# ---------------------------------------------------------------------------
# Q-network
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    """MLP: state_dim -> 128 -> 128 -> action_dim with ReLU activations."""

    def __init__(self, state_dim=dino_env.STATE_DIM, action_dim=dino_env.N_ACTIONS, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ---------------------------------------------------------------------------
# DQN / Double DQN agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(
        self,
        state_dim=dino_env.STATE_DIM,
        action_dim=dino_env.N_ACTIONS,
        hidden_dim=128,
        lr=1e-3,
        gamma=0.99,
        buffer_capacity=50_000,
        batch_size=64,
        target_update_every=500,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        double=False,
        device="cpu",
        seed=42,
        tau=0.0,
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.buffer_capacity = int(buffer_capacity)
        self.batch_size = int(batch_size)
        self.target_update_every = int(target_update_every)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.double = bool(double)
        self.tau = float(tau)        # > 0: Polyak soft target update per gradient step
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(int(seed))
        self.policy_net = QNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim, self.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(), lr=self.lr, foreach=False
        )
        self.buffer = ReplayBuffer(self.buffer_capacity, self.state_dim)

        self.epsilon = self.epsilon_start
        self.steps_done = 0         # gradient updates performed (for target sync)
        self.episodes_done = 0

    # ------------------------------------------------------------- inference
    def q_values(self, state):
        """Return Q(s, a) for all actions as a numpy array of shape (action_dim,)."""
        with torch.no_grad():
            s = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
            return self.policy_net(s).squeeze(0).cpu().numpy()

    def select_action(self, state, explore=True):
        """Epsilon-greedy when explore=True (training), greedy argmax otherwise."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        return int(np.argmax(self.q_values(state)))

    # --------------------------------------------------------------- learning
    def store(self, state, action, reward, next_state, done):
        """Add one transition. `done` must be True only for true terminal states
        (collision), NOT for time-limit truncation."""
        self.buffer.push(state, action, reward, next_state, done)

    def update(self):
        """One gradient step on a sampled minibatch. Returns the loss or None."""
        if len(self.buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size, self.rng)
        states_t = torch.as_tensor(states, device=self.device)
        actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_t = torch.as_tensor(next_states, device=self.device)
        dones_t = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        q_sa = self.policy_net(states_t).gather(1, actions_t)
        with torch.no_grad():
            if self.double:
                # Double DQN: policy net selects the next action, target net evaluates it.
                next_actions = self.policy_net(next_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_t).gather(1, next_actions)
            else:
                # Standard DQN: target net both selects and evaluates (max).
                next_q = self.target_net(next_t).max(dim=1, keepdim=True).values
            target = rewards_t + self.gamma * (1.0 - dones_t) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient-norm clipping is a standard DQN stabiliser against the large
        # -100 crash targets (not specified by the PRD, kept mild at norm 10).
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.steps_done += 1
        if self.tau > 0:
            # Soft (Polyak) target update: theta_target <- (1-tau)*theta_target + tau*theta
            with torch.no_grad():
                for p_t, p in zip(self.target_net.parameters(), self.policy_net.parameters()):
                    p_t.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        elif self.steps_done % self.target_update_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        """Call once per episode: epsilon = max(eps_end, eps * decay)."""
        self.episodes_done += 1
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return self.epsilon

    # ------------------------------------------------------------ persistence
    @property
    def algo(self):
        return "double_dqn" if self.double else "dqn"

    def get_config(self):
        return {
            "algo": self.algo,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "lr": self.lr,
            "gamma": self.gamma,
            "buffer_capacity": self.buffer_capacity,
            "batch_size": self.batch_size,
            "target_update_every": self.target_update_every,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "double": self.double,
            "tau": self.tau,
        }

    def save(self, path, extra=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "model_state_dict": self.policy_net.state_dict(),
            "config": self.get_config(),
            "algo": self.algo,
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
            "episodes_done": self.episodes_done,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_net.load_state_dict(ckpt["model_state_dict"])
        self.target_net.load_state_dict(ckpt["model_state_dict"])
        self.policy_net.eval()
        self.target_net.eval()
        self.epsilon = float(ckpt.get("epsilon", self.epsilon))
        return ckpt


def load_agent(path, device="cpu"):
    """Build a DQNAgent from a saved checkpoint (weights + config) and return (agent, ckpt)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    agent = DQNAgent(
        state_dim=cfg.get("state_dim", dino_env.STATE_DIM),
        action_dim=cfg.get("action_dim", dino_env.N_ACTIONS),
        hidden_dim=cfg.get("hidden_dim", 128),
        gamma=cfg.get("gamma", 0.99),
        double=bool(cfg.get("double", ckpt.get("algo") == "double_dqn")),
        device=device,
    )
    agent.load(path)
    return agent, ckpt


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
class RuleBasedAgent:
    """Static heuristic that reads the 11-feature state vector directly.

    Rules (thresholds in frames of travel at the current speed):
      * cactus        -> JUMP when within JUMP_LEAD_FRAMES of contact
      * low bird      -> JUMP (ducking collides with it)
      * mid bird      -> DUCK when within DUCK_LEAD_FRAMES
      * high bird     -> RUN (passes over a standing dino; jumping would hit it)
    """

    name = "Rule-Based"
    JUMP_LEAD_FRAMES = 8.0
    DUCK_LEAD_FRAMES = 20.0

    def select_action(self, state, explore=True):
        s = np.asarray(state, dtype=np.float32)
        dino_y = float(s[0]) * dino_env.MAX_JUMP_HEIGHT
        on_ground = dino_y <= 0.5
        speed = float(s[3]) * dino_env.MAX_SPEED
        dist = float(s[4]) * dino_env.WORLD_W
        width = float(s[5]) * dino_env.MAX_OBS_W
        obs_y = float(s[7]) * dino_env.Y_NORM

        if width <= 1e-6:
            return dino_env.ACTION_RUN

        if obs_y > 1e-6:
            # Pterodactyl: decide by its bottom height above the ground.
            if obs_y >= dino_env.DINO_H:            # high bird -> run under
                return dino_env.ACTION_RUN
            if obs_y < dino_env.DUCK_H:             # low bird -> must jump
                if on_ground and dist <= speed * self.JUMP_LEAD_FRAMES:
                    return dino_env.ACTION_JUMP
                return dino_env.ACTION_RUN
            # Mid bird -> slide underneath.
            if dist <= speed * self.DUCK_LEAD_FRAMES:
                return dino_env.ACTION_DUCK
            return dino_env.ACTION_RUN

        # Cactus -> jump shortly before contact.
        if on_ground and dist <= speed * self.JUMP_LEAD_FRAMES:
            return dino_env.ACTION_JUMP
        return dino_env.ACTION_RUN

    def q_values(self, state):
        return None
