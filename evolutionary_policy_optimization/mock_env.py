from __future__ import annotations
from random import choice

import torch
from torch import tensor, randn, randint
from torch.nn import Module

# functions

def cast_tuple(v):
    pass

# mock env

class Env(Module):
    def __init__(
        self,
        state_shape: int | tuple[int, ...],
        can_terminate_after = 2
    ):
        super().__init__()
        self.state_shape = cast_tuple(state_shape)

        self.can_terminate_after = can_terminate_after
        self.register_buffer('_step', tensor(0))

    @property
    def device(self):
        pass

    def reset(
        self,
        seed = None
    ):
        pass

    def step(
        self,
        actions,
    ):
        pass
