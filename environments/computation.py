import numpy as np
from .dynamics import FlightDynamics


class OnboardComputer:
    hover_w = 120.0
    speed_power_coefficient = 0.012
    acceleration_power_coefficient = 0.8
    sensor_w = 4.0
    cpu_power_coefficient = 0.1
    cpu_nominal_ghz = 1.0
    cpu_min_ghz = 0.4
    cpu_max_ghz = 7.5
    cpu_action_gain = 1.95
    policy_delay_coeff = 0.20
    sensor_delay_coeff = 1.83
    actuator_delay_ms = 0.02
    benchmark_delay_ms = 0.2

    @staticmethod
    def execute(env, action: np.ndarray, acceleration: np.ndarray, alive: np.ndarray):
        p = env.physics
        dt = float(p.get('dt_s', FlightDynamics.dt_s))
        k_local = env.local_rounds

        sense = 0.5 * (action[..., 3] + 1.0)
        cpu_ghz = np.clip(
            float(p.get('cpu_nominal_ghz', OnboardComputer.cpu_nominal_ghz))
            * np.exp(float(p.get('cpu_action_gain', OnboardComputer.cpu_action_gain)) * action[..., 4]),
            float(p.get('cpu_min_ghz', OnboardComputer.cpu_min_ghz)),
            float(p.get('cpu_max_ghz', OnboardComputer.cpu_max_ghz)),
        )
        c2_step_ms = (
            float(p.get('policy_delay_coeff', OnboardComputer.policy_delay_coeff))
            + float(p.get('sensor_delay_coeff', OnboardComputer.sensor_delay_coeff))
            * env.workload
            * (0.40 + 0.60 * sense)
        ) / cpu_ghz + float(p.get('actuator_delay_ms', OnboardComputer.actuator_delay_ms))

        local_delay_ms = k_local * c2_step_ms + env.update_delay_ms
        if 'Benchmark' in env.names:
            bench_idx = env.names.index('Benchmark')
            local_delay_ms[:, bench_idx] = float(
                p.get('benchmark_delay_ms', OnboardComputer.benchmark_delay_ms)
            )

        speed = np.linalg.norm(env.velocity, axis=-1)
        propulsion_w = (
            float(p.get('hover_w', OnboardComputer.hover_w))
            + float(p.get('speed_power_coefficient', OnboardComputer.speed_power_coefficient)) * (speed ** 3)
            + float(p.get('acceleration_power_coefficient', OnboardComputer.acceleration_power_coefficient))
            * np.sum(acceleration ** 2, axis=-1)
        )
        cpu_w = float(p.get('cpu_power_coefficient', OnboardComputer.cpu_power_coefficient)) * (cpu_ghz ** 2.2)
        consumption_j = (
            propulsion_w
            + cpu_w
            + float(p.get('sensor_w', OnboardComputer.sensor_w)) * (0.5 + sense)
            + env.tx_power
        ) * dt * alive
        env.energy = np.maximum(0.0, env.energy - consumption_j)
        return sense, c2_step_ms, local_delay_ms
