import pickle
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from src.utils.paths import ensure_dir

from .network_mlp import MLPQ
from .prioritized_replay import PrioritizedReplay

Q_TIE_EPS = 0.05


class DQNAgent:
    def __init__(self, env, ctx, hidden_dim = 64, lr=1e-4, gamma=0.995, tau=0.0015,
                 epsilon_start=1.0, beta_start=0.4, batch_size=64):

        self.env    = env
        self.ctx    = ctx
        self.gamma  = gamma
        self.tau    = tau
        self.beta   = beta_start
        self.epsilon = epsilon_start
        self.batch_size = batch_size
        self.tie_break_count = 0
        self.hidden_dim = hidden_dim


        # number of joint actions (NOT number of nodes)
        if isinstance(env.action_space, spaces.MultiDiscrete):
            self.n_actions_r1 = env.action_space.nvec[0]
            self.n_actions_r2 = env.action_space.nvec[1]
            self.n_actions = int(self.n_actions_r1 * self.n_actions_r2)
        else:
            raise ValueError("This agent requires MultiDiscrete action space.")

        # ============================================================
        # Networks
        # ============================================================
        obs_dim = env.observation_space.shape[0]
        self.q_net      = MLPQ(obs_dim, n_actions=self.n_actions, n_hidden = self.hidden_dim)
        self.target_net = MLPQ(obs_dim, n_actions=self.n_actions, n_hidden = self.hidden_dim)

        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr, eps=1e-7)
        self.replay    = PrioritizedReplay(alpha=0.5, capacity=50_000)

    # ============================================================
    #  Action Selection
    # ============================================================
    def select_action(self, X, env):
        valid = env._get_valid_actions()  # list of joint flat action ids

        # ε-greedy exploration
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(valid))

        # Forward pass
        with torch.no_grad():
            q_vec = self.q_net(torch.as_tensor(X[None], dtype=torch.float32))[0].numpy()

        # Select best valid action
        return int(valid[np.argmax(q_vec[valid])])


    # ============================================================
    # DDQN Target Calculation
    # ============================================================
    def _ddqn_best_next(self, next_q_online, next_q_target, r1_idx, r2_idx,
                        r1_nbrs, r2_nbrs):

        B = len(r1_idx)
        out = np.zeros(B, dtype=np.float32)

        for b in range(B):
            legal1 = [r1_idx[b]] + list(r1_nbrs[b])
            legal2 = [r2_idx[b]] + list(r2_nbrs[b])

            joint_valid = []
            for i_rel, _ in enumerate(legal1):
                for j_rel, _ in enumerate(legal2):
                    flat = i_rel * self.n_actions_r2 + j_rel
                    joint_valid.append(flat)

            joint_valid = np.array(joint_valid, np.int32)

            # ONLINE selects best
            q_online = next_q_online[b].numpy()
            q_online_valid = q_online[joint_valid]
            idx = np.argmax(q_online_valid)
            best_joint = joint_valid[idx]

            # TARGET evaluates
            q_target = next_q_target[b].numpy()
            out[b] = q_target[best_joint]

        return torch.from_numpy(out)

    # ============================================================
    #  Training Step
    # ============================================================
    def train_step(self):
        if len(self.replay) < self.batch_size:
            return

        (Xs, actions, rewards, next_Xs, dones,
         idxs, weights,
         r1_idx, r2_idx, r1_nbrs, r2_nbrs) = self.replay.sample(
            self.batch_size, beta=self.beta
        )

        # Convert to tensors
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32)
        dones_t   = torch.as_tensor(dones, dtype=torch.float32)
        weights_t = torch.as_tensor(weights, dtype=torch.float32)
        actions_t = torch.as_tensor(actions, dtype=torch.long)

        # Flatten observations
        Xs_flat      = torch.as_tensor(Xs, dtype=torch.float32).reshape(self.batch_size, -1)
        next_Xs_flat = torch.as_tensor(next_Xs, dtype=torch.float32).reshape(self.batch_size, -1)

        # Q(s')
        with torch.no_grad():
            next_q_online = self.q_net(next_Xs_flat)
            next_q_target = self.target_net(next_Xs_flat)

        # masked DDQN target values
        next_best = self._ddqn_best_next(
            next_q_online, next_q_target,
            r1_idx, r2_idx, r1_nbrs, r2_nbrs
        )

        # TD target
        target = rewards_t + (1.0 - dones_t) * self.gamma * next_best

        # ============================================================
        # Loss + Backprop
        # ============================================================
        q_all = self.q_net(Xs_flat)
        self.last_mean_q = float(q_all.detach().mean())

        chosen_q = q_all.gather(1, actions_t[:, None]).squeeze(1)
        td = target - chosen_q
        loss = torch.mean(weights_t * (td ** 2))

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # PER priority update
        self.replay.update_priorities(idxs, np.minimum(np.abs(td.detach().numpy()), 50))

        # Soft update target network
        with torch.no_grad():
            for t, s in zip(self.target_net.parameters(), self.q_net.parameters()):
                t.mul_(1 - self.tau).add_(self.tau * s)

        self.last_loss = float(loss.detach())

    # ============================================================
    # Save / Load
    # ============================================================
    def save(self, path, episode=0, epoch=0):
        path = ensure_dir(Path(path))
        torch.save(self.q_net.state_dict(), path / "q_net.pt")
        torch.save(self.target_net.state_dict(), path / "target_net.pt")
        meta = dict(epsilon=self.epsilon, episode=episode, epoch=epoch)
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump(meta, f)

    def load(self, path):
        path = Path(path)
        for net, name in ((self.q_net, "q_net.pt"), (self.target_net, "target_net.pt")):
            net.load_state_dict(torch.load(path / name, map_location="cpu", weights_only=True))
        meta = {"epsilon": 1.0}
        mp = path / "meta.pkl"
        if mp.exists():
            with open(mp, "rb") as f:
                meta = pickle.load(f)
        self.epsilon = meta.get("epsilon", 1.0)
        return meta
