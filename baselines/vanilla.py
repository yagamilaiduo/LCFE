from .base import BaseMethod


class Vanilla(BaseMethod):
    def policy_step(self, anchor, g_prev, h_avail, c2_prev, alpha):
        return self.domain.project(anchor + alpha * g_prev)
