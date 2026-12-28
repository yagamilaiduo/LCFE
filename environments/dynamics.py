import numpy as np


class FlightDynamics:
    area_m = 5000.0
    min_altitude_m = 50.0
    max_altitude_m = 250.0
    max_speed_m_s = 20.0
    max_acceleration_m_s2 = 4.0
    drag_per_s = 0.06
    dt_s = 2.8

    @staticmethod
    def advance(env, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)
        p = env.physics
        dt = float(p.get('dt_s', FlightDynamics.dt_s))
        area_m = float(p.get('area_m', FlightDynamics.area_m))
        min_alt = float(p.get('min_altitude_m', FlightDynamics.min_altitude_m))
        max_alt = float(p.get('max_altitude_m', FlightDynamics.max_altitude_m))
        max_speed = float(p.get('max_speed_m_s', FlightDynamics.max_speed_m_s))
        max_acc = float(p.get('max_acceleration_m_s2', FlightDynamics.max_acceleration_m_s2))
        drag = float(p.get('drag_per_s', FlightDynamics.drag_per_s))

        alive = env.active & (env.energy > 0.0)
        env.velocity = np.where(alive[..., None], env.velocity, 0.0)
        acceleration = max_acc * action[..., :3] - drag * (env.velocity - env.wind[:, None, None, :])
        acceleration = acceleration * alive[..., None]
        env.velocity = env.velocity + acceleration * dt
        speed = np.linalg.norm(env.velocity, axis=-1, keepdims=True)
        env.velocity = env.velocity * np.minimum(1.0, max_speed / np.maximum(speed, 1e-12))
        env.position = env.position + env.velocity * dt * alive[..., None]
        env.position[..., :2] = np.clip(env.position[..., :2], 0.0, area_m)
        env.position[..., 2] = np.clip(env.position[..., 2], min_alt, max_alt)
        env.time += dt
        env.target = env.target + env.target_velocity * dt
        env.target[..., :2] = np.clip(env.target[..., :2], 100.0, area_m - 100.0)
        return action, acceleration, alive
