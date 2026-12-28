import numpy as np


class RicianLink:
    channel_rho = 0.95
    shadowing_std_db = 1.65

    @staticmethod
    def initialize(env):
        N = env.shape[2]
        D = env.param_dim
        k = float(env.config['rician_K'])
        shadow_db = float(env.physics.get('shadowing_std_db', RicianLink.shadowing_std_db))
        shadow_std_ln = shadow_db * np.log(10.0) / 20.0
        env.shadow_ln = (
            env._random((N,), normal=True) * shadow_std_ln
            if shadow_std_ln > 0.0
            else np.zeros(env.shape, dtype=np.float64)
        )
        real = env._random((N, D), normal=True)
        imag = env._random((N, D), normal=True)
        env.fading = (real + 1j * imag) / np.sqrt(2.0)
        h_small = np.sqrt(k / (k + 1.0)) + env.fading / np.sqrt(k + 1.0)
        env.channel = np.exp(env.shadow_ln)[..., None] * h_small
        env.previous_channel = env.channel.copy()

    @staticmethod
    def advance_round(env):
        env.previous_channel = env.channel.copy()
        rho = float(env.physics.get('channel_rho', RicianLink.channel_rho))
        k = float(env.config['rician_K'])
        N = env.shape[2]
        D = env.param_dim
        shadow_db = float(env.physics.get('shadowing_std_db', RicianLink.shadowing_std_db))
        shadow_std_ln = shadow_db * np.log(10.0) / 20.0
        if shadow_std_ln > 0.0:
            env.shadow_ln = (
                rho * env.shadow_ln
                + np.sqrt(max(0.0, 1.0 - rho * rho)) * shadow_std_ln * env._random((N,), normal=True)
            )
        fresh = (env._random((N, D), normal=True) + 1j * env._random((N, D), normal=True)) / np.sqrt(2.0)
        env.fading = rho * env.fading + np.sqrt(max(0.0, 1.0 - rho * rho)) * fresh
        h_small = np.sqrt(k / (k + 1.0)) + env.fading / np.sqrt(k + 1.0)
        env.channel = np.exp(env.shadow_ln)[..., None] * h_small
