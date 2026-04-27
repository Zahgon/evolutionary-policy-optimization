import torch
from torch.nn import Module

from evolutionary_policy_optimization.epo import create_agent, Agent

class GymnasiumEnvWrapper(Module):
    def __init__(
        self,
        env
    ):
        super().__init__()
        self.env = env

    def reset(self, *args, **kwargs):
        pass

    def step(self, *args, **kwargs):
        pass

    def to_agent_hparams(self):
        pass

    def to_epo_agent(
        self,
        *args,
        **kwargs
    ) -> Agent:

        pass
