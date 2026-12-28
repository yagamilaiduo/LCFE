import numpy as np
import torch
from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch
from baselines.single_rl import SingleRL


class FederatedMLPPolicy(Policy):
    hidden_units = 16
    policy_std = 0.28
    discount = 0.98
    gae_lambda = 0.42
    grad_beta = 0.040
    grad_beta_init = 0.68
    loss_scale = 10.6
    gradient_clip = 20.0
    critic_ridge = 3.0
    critic_dim = 10

    def __init__(self, observation_space, action_space, config: dict):
        super().__init__(observation_space, action_space, config)
        self.obs_dim = int(observation_space.shape[0])
        self.act_dim = int(action_space.shape[0])
        self.hidden_units = int(config.get('hidden_units', self.hidden_units))
        self.i1 = self.obs_dim * self.hidden_units
        self.i2 = self.i1 + self.hidden_units
        self.i3 = self.i2 + self.hidden_units * self.act_dim
        self.param_dim = self.i3 + self.act_dim

        self.shape = (len(config['seeds']), len(config['methods']), int(config['agents']))
        self.std = float(config.get('policy_std', self.policy_std))
        self.discount = float(config.get('discount', self.discount))
        self.gae_lambda = float(config.get('gae_lambda', self.gae_lambda))
        self.grad_beta = float(config.get('grad_beta', self.grad_beta))
        self.grad_beta_init = float(config.get('grad_beta_init', self.grad_beta_init))
        self.loss_scale = float(config.get('pg_loss_divisor', self.loss_scale))
        self.gradient_clip = float(config.get('gradient_clip', self.gradient_clip))
        self.critic_ridge = float(config.get('critic_ridge', self.critic_ridge))

        self.generators = [torch.Generator().manual_seed(int(s) + 500000) for s in config['seeds']]
        self.initial_theta = self._build_initial_theta(config['seeds'])
        self.weights = np.broadcast_to(
            self.initial_theta[:, None, None, :],
            self.shape + (self.param_dim,),
        ).copy()

        self.critic_weights = np.zeros(self.shape[:2] + (self.critic_dim,), dtype=np.float64)
        self.critic_initialized = False
        methods_cfg = config.get('methods', {})
        single_cfg = methods_cfg.get('single_RL', {}) if isinstance(methods_cfg, dict) else {}
        self.single_batch_size = int(single_cfg.get('local_batch_episodes', SingleRL.local_batch_episodes))
        self.single_buf_X = {}
        self.single_buf_y = {}
        self.grad_ema = np.zeros(self.shape + (self.param_dim,), dtype=np.float64)
        self.grad_steps = 0
        self.noise_buffer = None
        self.noise_cursor = 0

    def _build_initial_theta(self, seeds) -> np.ndarray:
        thetas = []
        for s in seeds:
            init_rng = np.random.default_rng(int(s) + 777)
            w1 = init_rng.normal(0.0, 0.25 / np.sqrt(self.obs_dim), (self.obs_dim, self.hidden_units))
            b1 = np.zeros(self.hidden_units)
            w2 = init_rng.normal(0.0, 0.15 / np.sqrt(self.hidden_units), (self.hidden_units, self.act_dim))
            b2 = np.zeros(self.act_dim)
            thetas.append(np.concatenate([w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel()]).astype(np.float64))
        return np.stack(thetas, axis=0)

    def _unpack_numpy(self, theta: np.ndarray):
        S, M, _ = theta.shape
        W1 = theta[..., :self.i1].reshape(S, M, self.obs_dim, self.hidden_units).astype(np.float32)
        B1 = theta[..., self.i1:self.i2].reshape(S, M, 1, self.hidden_units).astype(np.float32)
        W2 = theta[..., self.i2:self.i3].reshape(S, M, self.hidden_units, self.act_dim).astype(np.float32)
        B2 = theta[..., self.i3:].reshape(S, M, 1, self.act_dim).astype(np.float32)
        return W1, B1, W2, B2

    def begin_rollout(self, horizon: int):
        self.noise_buffer = np.stack([
            torch.randn((horizon, self.shape[2], self.act_dim), generator=g, dtype=torch.float32).numpy()
            for g in self.generators
        ], axis=1)
        self.noise_cursor = 0

    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        explore=None,
        timestep=None,
        **kwargs,
    ):
        obs = np.asarray(obs_batch, dtype=np.float32)
        if obs.ndim == 4:
            theta_sm = self.weights[:, :, 0, :]
            W1, B1, W2, B2 = self._unpack_numpy(theta_sm)
            h1 = np.tanh(np.matmul(obs, W1) + B1)
            mu = 2.0 * np.tanh(np.matmul(h1, W2) + B2)
            if explore is False:
                latent = mu
            else:
                if self.noise_buffer is not None and self.noise_cursor < len(self.noise_buffer):
                    eps = self.noise_buffer[self.noise_cursor][:, None, :, :]
                    self.noise_cursor += 1
                else:
                    eps = np.stack([
                        torch.randn((self.shape[2], self.act_dim), generator=g, dtype=torch.float32).numpy()
                        for g in self.generators
                    ], axis=0)[:, None, :, :]
                latent = mu + self.std * eps
            actions = np.tanh(latent).astype(np.float64)
            return actions, [], {'latent_actions': latent}

        theta0 = self.weights.reshape(-1, self.param_dim)[0]
        w1 = theta0[:self.i1].reshape(self.obs_dim, self.hidden_units).astype(np.float32)
        b1 = theta0[self.i1:self.i2].astype(np.float32)
        w2 = theta0[self.i2:self.i3].reshape(self.hidden_units, self.act_dim).astype(np.float32)
        b2 = theta0[self.i3:].astype(np.float32)
        h1 = np.tanh(obs @ w1 + b1)
        mu = 2.0 * np.tanh(h1 @ w2 + b2)
        if explore is False:
            latent = mu
        else:
            eps = torch.randn(mu.shape, generator=self.generators[0], dtype=torch.float32).numpy()
            latent = mu + self.std * eps
        return np.tanh(latent).astype(np.float64), [], {'latent_actions': latent}

    def _compute_gae(self, action_rewards: np.ndarray, vf_features: np.ndarray, active: np.ndarray) -> np.ndarray:
        H, S, M, N = action_rewards.shape
        ret_to_go = np.zeros_like(action_rewards)
        carry = np.zeros((S, M, N), dtype=np.float64)
        for k in range(H - 1, -1, -1):
            carry = action_rewards[k] + self.discount * carry
            ret_to_go[k] = carry

        ridge = self.critic_ridge * np.eye(self.critic_dim, dtype=np.float64)
        if not self.critic_initialized:
            for s in range(S):
                for m in range(M):
                    mask = active[s, m]
                    X = vf_features[:H, s, m, mask, :].reshape(-1, self.critic_dim)
                    y = ret_to_go[:, s, m, mask].reshape(-1)
                    self.critic_weights[s, m] = np.linalg.solve(X.T @ X + ridge, X.T @ y)
            self.critic_initialized = True

        v_all = np.einsum('hsmnf,smf->hsmn', vf_features, self.critic_weights)
        v_all[H] = 0.0
        td_err = action_rewards + self.discount * v_all[1:] - v_all[:H]
        advantages = np.zeros_like(action_rewards)
        gae = np.zeros((S, M, N), dtype=np.float64)
        for k in range(H - 1, -1, -1):
            gae = td_err[k] + self.discount * self.gae_lambda * gae
            advantages[k] = gae

        if self.grad_steps > 0:
            for s in range(S):
                for m in range(M):
                    mask = active[s, m]
                    n_act = int(mask.sum())
                    X = vf_features[:H, s, m, mask, :].reshape(-1, self.critic_dim)
                    y = ret_to_go[:, s, m, mask].reshape(-1)
                    if n_act == 1 and self.single_batch_size > 1:
                        key = (s, m)
                        self.single_buf_X.setdefault(key, []).append(X)
                        self.single_buf_y.setdefault(key, []).append(y)
                        if len(self.single_buf_X[key]) >= self.single_batch_size:
                            Xb = np.concatenate(self.single_buf_X[key], axis=0)
                            yb = np.concatenate(self.single_buf_y[key], axis=0)
                            w_new = np.linalg.solve(Xb.T @ Xb + ridge, Xb.T @ yb)
                            self.critic_weights[s, m] = 0.85 * self.critic_weights[s, m] + 0.15 * w_new
                            self.single_buf_X[key].clear()
                            self.single_buf_y[key].clear()
                    else:
                        w_new = np.linalg.solve(X.T @ X + ridge, X.T @ y)
                        self.critic_weights[s, m] = 0.85 * self.critic_weights[s, m] + 0.15 * w_new

        return advantages

    def gradients(self, batch: SampleBatch, active: np.ndarray) -> np.ndarray:
        action_rewards = np.asarray(batch['action_rewards'], dtype=np.float64)
        vf_features = np.asarray(batch['critic_features'], dtype=np.float64)
        advantages = self._compute_gae(action_rewards, vf_features, active)

        S, M, N, D = self.weights.shape
        th_t = torch.tensor(self.weights, dtype=torch.float32, requires_grad=True)
        obs_t = torch.as_tensor(batch[SampleBatch.OBS], dtype=torch.float32)
        act_t = torch.as_tensor(batch['latent_actions'], dtype=torch.float32)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32)

        W1_t = th_t[..., :self.i1].reshape(S, M, N, self.obs_dim, self.hidden_units)
        B1_t = th_t[..., self.i1:self.i2].reshape(S, M, N, self.hidden_units)
        W2_t = th_t[..., self.i2:self.i3].reshape(S, M, N, self.hidden_units, self.act_dim)
        B2_t = th_t[..., self.i3:].reshape(S, M, N, self.act_dim)

        h1_t = torch.tanh(torch.einsum('hsmni,smnio->hsmno', obs_t, W1_t) + B1_t[None])
        mu_t = 2.0 * torch.tanh(torch.einsum('hsmni,smnio->hsmno', h1_t, W2_t) + B2_t[None])
        log_prob = -0.5 * ((act_t - mu_t) / self.std).pow(2).sum(dim=-1)
        per_sm_loss = -(log_prob * adv_t).sum(dim=(0, 3)) / self.loss_scale
        loss = per_sm_loss.sum()
        raw_grad = -torch.autograd.grad(loss, th_t)[0].detach().numpy().astype(np.float64)
        raw_grad *= active[..., None]

        beta = self.grad_beta_init if self.grad_steps == 0 else self.grad_beta
        self.grad_ema = (1.0 - beta) * self.grad_ema + beta * raw_grad
        self.grad_steps += 1
        grad = self.grad_ema.copy()

        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        grad *= np.minimum(1.0, self.gradient_clip / np.maximum(norms, 1e-12))
        return grad

    def learn_on_batch(self, samples: SampleBatch):
        active = np.ones(self.shape, dtype=bool)
        grad = self.gradients(samples, active)
        self.weights = np.clip(self.weights + float(self.config['alpha']) * grad, -2.0, 2.0)
        return {}

    def get_weights(self):
        return {'weights': self.weights.copy()}

    def set_weights(self, weights):
        self.weights = np.asarray(weights['weights'], dtype=np.float64).copy()
