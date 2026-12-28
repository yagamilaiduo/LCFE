import numpy as np
from .dynamics import FlightDynamics


class ObservationEncoder:
    @staticmethod
    def encode(env, emit_dict: bool = True):
        p = env.physics
        tracking_scale = float(p.get('tracking_scale_m', env.tracking_scale_m))
        max_speed = float(p.get('max_speed_m_s', FlightDynamics.max_speed_m_s))
        battery_j = float(p.get('battery_j', env.battery_j))
        rel_p = np.clip((env.target - env.position) / tracking_scale, -5.0, 5.0)
        rel_v = (env.target_velocity - env.velocity) / max_speed
        vel_n = env.velocity / max_speed
        energy_n = (env.energy / battery_j)[..., None]
        ch_r = env.channel.real.mean(axis=-1)[..., None]
        ch_i = env.channel.imag.mean(axis=-1)[..., None]
        ch_mag = np.abs(env.channel).mean(axis=-1)[..., None]
        wind_x = np.broadcast_to(
            (env.wind[:, 0] / max_speed)[:, None, None, None],
            env.shape + (1,),
        )
        wl_dev = (env.workload - 1.0)[..., None]

        obs = np.concatenate(
            (rel_p, rel_v, vel_n, energy_n, ch_r, ch_i, ch_mag, wind_x, wl_dev),
            axis=-1,
        )
        env.observation = np.clip(obs, -10.0, 10.0).astype(np.float32)
        if emit_dict:
            return {a: env.observation[idx] for a, idx in env.agent_index.items()}
        return env.observation

    @staticmethod
    def critic_features(env, step_index: int, horizon: int) -> np.ndarray:
        p = env.physics
        tracking_scale = float(p.get('tracking_scale_m', env.tracking_scale_m))
        max_speed = float(p.get('max_speed_m_s', FlightDynamics.max_speed_m_s))
        rel_p = (env.target - env.position) / tracking_scale
        rel_v = (env.target_velocity - env.velocity) / max_speed
        dist_n = np.linalg.norm(rel_p, axis=-1)
        closing = np.sum(rel_p * rel_v, axis=-1) / (dist_n + 0.1)
        rem = float(horizon - step_index) / float(horizon)
        wl_dev = env.workload - 1.0
        return np.stack((
            np.ones_like(dist_n),
            1.0 / (1.0 + dist_n ** 2),
            np.minimum(dist_n, 4.0),
            np.linalg.norm(rel_v, axis=-1),
            closing,
            np.full_like(dist_n, rem),
            rem * np.minimum(dist_n, 4.0),
            rem / (1.0 + dist_n ** 2),
            wl_dev,
            rem * wl_dev,
        ), axis=-1)
