import numpy as np
import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from channel.rician import RicianLink
from common.policy_gradient import FederatedMLPPolicy
from constraints.local_update import LCFELocalSolver
from ota.transmit import AnalogTransmitter
from .computation import OnboardComputer
from .dynamics import FlightDynamics
from .observation import ObservationEncoder
from .reward import EmbodiedReward


class AAVMultiAgentEnv(MultiAgentEnv):
    obs_dim = 15
    act_dim = 5
    episode_steps = 36
    battery_j = 180000.0
    tracking_scale_m = 50.0
    initial_altitude_m = 100.0
    initial_velocity_std_m_s = 0.5
    target_radius_min_m = 45.0
    target_radius_max_m = 85.0
    target_speed_std_m_s = 0.3
    hardware_heterogeneity_std = 0.22
    workload_heterogeneity = 0.14
    wind_std_m_s = 1.5
    wind_rho = 0.99

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.physics = config.get('physics', {})
        self.names = list(config['methods'])
        self.shape = (len(config['seeds']), len(self.names), int(config['agents']))
        self.hidden_units = int(config.get('hidden_units', FederatedMLPPolicy.hidden_units))
        self.episode_steps = int(config.get('episode_steps', self.episode_steps))
        self.local_rounds = int(config.get('local_rounds', LCFELocalSolver.local_rounds))
        self.delay_update_coeff = float(config.get('delay_update_coeff', LCFELocalSolver.delay_update_coeff))
        self.param_dim = (
            self.obs_dim * self.hidden_units
            + self.hidden_units
            + self.hidden_units * self.act_dim
            + self.act_dim
        )
        self.rngs = [np.random.default_rng(s) for s in config['seeds']]

        self.active = np.ones(self.shape, dtype=bool)
        if 'single_RL' in self.names:
            self.active[:, self.names.index('single_RL'), 1:] = False

        self.agent_index = {}
        for s, m, n in np.argwhere(self.active):
            self.agent_index[f's{s}_{self.names[m]}_a{n}'] = (int(s), int(m), int(n))
        self.possible_agents = list(self.agent_index)
        self.agents = self.possible_agents.copy()
        self._agent_ids = set(self.agents)

        self.observation_space = gym.spaces.Box(-10.0, 10.0, (self.obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.act_dim,), np.float32)
        self.observation_spaces = {a: self.observation_space for a in self.agents}
        self.action_spaces = {a: self.action_space for a in self.agents}

        hw_std = float(self.physics.get('hardware_heterogeneity_std', self.hardware_heterogeneity_std))
        self.hw_scale = np.clip(
            1.0 + hw_std * self._random((self.shape[2],), normal=True),
            0.65,
            1.55,
        )
        self.wind = np.zeros((self.shape[0], 3), dtype=np.float64)
        self.round = 0
        self.time = 0.0
        self.step_number = 0
        self.delta = np.zeros(self.shape + (self.param_dim,), dtype=np.float64)
        self.precoder = np.zeros(self.shape + (self.param_dim,), dtype=np.complex128)
        self.tx_signal = np.zeros_like(self.precoder)
        self.tx_power = np.zeros(self.shape, dtype=np.float64)
        self.update_delay_ms = np.zeros(self.shape, dtype=np.float64)
        self.last_metrics = {}
        self._channel_initialized = False

    def _random(self, size, normal: bool = True) -> np.ndarray:
        values = np.stack([r.normal(size=size) if normal else r.random(size) for r in self.rngs])
        return np.broadcast_to(values[:, None], (self.shape[0], self.shape[1]) + tuple(size)).copy()

    def advance_channel(self):
        if not self._channel_initialized:
            self.position = np.zeros(self.shape + (3,), dtype=np.float64)
            RicianLink.initialize(self)
            self._channel_initialized = True
        else:
            RicianLink.advance_round(self)

    def reset(self, *, seed=None, options=None, emit_dict: bool = True):
        if seed is not None:
            self.rngs = [np.random.default_rng(seed + i) for i in range(self.shape[0])]
            self._channel_initialized = False
        self.agents = self.possible_agents.copy()
        self.time = 0.0
        self.step_number = 0
        p = self.physics

        if not self._channel_initialized:
            self.advance_channel()

        area_m = float(p.get('area_m', FlightDynamics.area_m))
        rho_w = float(p.get('wind_rho', self.wind_rho))
        wind_std = float(p.get('wind_std_m_s', self.wind_std_m_s))
        wind_innov = np.stack([r.normal(size=3) for r in self.rngs])
        self.wind = rho_w * self.wind + np.sqrt(max(0.0, 1.0 - rho_w ** 2)) * wind_std * wind_innov
        self.wind[:, 2] *= 0.3

        pos0 = self._random((self.shape[2], 3), normal=False)
        pos0[..., :2] = 200.0 + pos0[..., :2] * (area_m - 400.0)
        pos0[..., 2] = float(p.get('initial_altitude_m', self.initial_altitude_m)) + 20.0 * pos0[..., 2]
        self.position = pos0
        self.velocity = self._random((self.shape[2], 3), normal=True) * float(
            p.get('initial_velocity_std_m_s', self.initial_velocity_std_m_s)
        )
        self.energy = np.full(self.shape, float(p.get('battery_j', self.battery_j)), dtype=np.float64)

        ang = self._random((self.shape[2],), normal=False) * (2.0 * np.pi)
        r_min = float(p.get('target_radius_min_m', self.target_radius_min_m))
        r_max = float(p.get('target_radius_max_m', self.target_radius_max_m))
        rad = r_min + self._random((self.shape[2],), normal=False) * (r_max - r_min)
        dz = self._random((self.shape[2],), normal=True) * 8.0
        offset = np.stack((rad * np.cos(ang), rad * np.sin(ang), dz), axis=-1)
        self.target = self.position + offset
        self.target[..., :2] = np.clip(self.target[..., :2], 100.0, area_m - 100.0)
        self.target_velocity = self._random((self.shape[2], 3), normal=True) * float(
            p.get('target_speed_std_m_s', self.target_speed_std_m_s)
        )
        self.target_velocity[..., 2] = 0.0

        wl_noise = float(p.get('workload_heterogeneity', self.workload_heterogeneity)) * self._random(
            (self.shape[2],), normal=True
        )
        self.workload = np.clip(self.hw_scale + wl_noise, 0.65, 1.65)

        obs = ObservationEncoder.encode(self, emit_dict=emit_dict)
        return obs, {}

    def set_transmission(self, delta: np.ndarray, precoder: np.ndarray, round_index: int):
        self.delta = np.asarray(delta, dtype=np.float64)
        self.precoder = np.asarray(precoder, dtype=np.complex128)
        self.round = int(round_index)
        self.tx_signal, self.tx_power = AnalogTransmitter.transmit(
            self.delta, self.precoder, self.active, self.names
        )
        self.update_delay_ms = (
            self.local_rounds * 0.5 * self.delay_update_coeff * np.sum(self.delta ** 2, axis=-1) * self.active
        )
        if 'Benchmark' in self.names:
            self.update_delay_ms[:, self.names.index('Benchmark')] = 0.0

    def step(self, action_dict: dict):
        action = np.zeros(self.shape + (self.act_dim,), dtype=np.float64)
        for a, value in action_dict.items():
            action[self.agent_index[a]] = value
        return self.step_array(action, emit_dict=True)

    def step_array(self, action: np.ndarray, emit_dict: bool = False):
        action, acceleration, alive = FlightDynamics.advance(self, action)
        sense, c2_step_ms, local_delay_ms = OnboardComputer.execute(
            self, action, acceleration, alive
        )
        reward, action_reward = EmbodiedReward.evaluate(
            self, sense, local_delay_ms, c2_step_ms, alive
        )
        observation = ObservationEncoder.encode(self, emit_dict=emit_dict)
        self.last_metrics = dict(
            power_w=self.tx_power,
            delay_ms=local_delay_ms,
            c2_ms=c2_step_ms,
            reward=reward,
            action_reward=action_reward,
        )
        self.step_number += 1
        if not emit_dict:
            return observation, reward
        done_trunc = self.step_number >= self.episode_steps
        terminated = {a: False for a in self.agents}
        terminated['__all__'] = False
        truncated = {a: done_trunc for a in self.agents}
        truncated['__all__'] = done_trunc
        rewards = {a: float(reward[idx]) for a, idx in self.agent_index.items()}
        return observation, rewards, terminated, truncated, {}
