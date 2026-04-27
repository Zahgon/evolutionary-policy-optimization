from random import uniform
from copy import deepcopy

import torch
from torch import Tensor
import torch.nn.functional as F
from torch.func import vmap, functional_call
from torch.nn import Module, ParameterList

import einx
from einops import rearrange, reduce, repeat

def exists(v):
    return v is not None

def l2norm(t, dim = -1):
    return F.normalize(t, dim = dim)

def shrink_and_perturb_(
    t: Tensor,
    shrink_factor = 0.4,
    perturb_factor = 0.1
):
    # Shrink & Perturb
    # Ash et al. https://arxiv.org/abs/1910.08475
    # Applied to PBT NAS here https://arxiv.org/abs/2307.15621 - (0.4, 0.1)

    assert 0. <= shrink_factor <= 1.
    noise = torch.randn_like(t)
    t.mul_(1. - shrink_factor).add_(noise * perturb_factor)
    return t

def crossover_weights(
    w1, w2,
    alpha = 0.5,
    shrink_perturb = False,
    shrink_factor = 0.4,
    perturb_factor = 0.1
):
    assert w1.shape == w2.shape

    no_batch = w1.ndim == 2

    if no_batch:
        w1, w2 = tuple(rearrange(t, '... -> 1 ...') for t in (w1, w2))

    assert w1.ndim == 3

    i, j = w1.shape[-2:]
    transpose = i < j

    if transpose:
        w1, w2 = tuple(rearrange(t, 'b i j -> b j i') for t in (w1, w2))

    rank = min(w2.shape[1:])
    assert rank >= 2

    batch = w1.shape[0]

    u1, s1, v1 = torch.svd(w1)
    u2, s2, v2 = torch.svd(w2)

    sign = einx.dot('b j d, b j d -> b d', v1, v2).sign()

    u2 = einx.multiply('b i d, b d -> b i d', u2, sign)
    v2 = einx.multiply('b j d, b d -> b j d', v2, sign)

    batch_randperm = torch.randn((batch, rank), device = w1.device).argsort(dim = -1)
    mask = batch_randperm < int(rank * alpha)

    u = einx.where('b d, b i d, b i d -> b i d', mask, u1, u2)
    s = einx.where('b d, b d, b d -> b d', mask, s1, s2)
    v = einx.where('b d, b j d, b j d -> b j d', mask, v1, v2)

    out = u @ torch.diag_embed(s) @ v.mT

    if transpose:
        out = rearrange(out, 'b j i -> b i j')

    if no_batch:
        out = rearrange(out, '1 ... -> ...')

    if shrink_perturb:
        shrink_and_perturb_(out, shrink_factor = shrink_factor, perturb_factor = perturb_factor)

    return out

def mutate_weight(
    w,
    mutation_strength = 1.
):

    i, j = w.shape[-2:]
    transpose = i < j

    if transpose:
        w = w.transpose(-1, -2)

    rank = min(w.shape[1:])
    assert rank >= 2

    u, s, v = torch.svd(w)

    u = u + torch.randn_like(u) * mutation_strength
    v = v + torch.randn_like(v) * mutation_strength

    u = l2norm(u, dim = -2)
    v = l2norm(v, dim = -1)

    out = u @ torch.diag_embed(s) @ v.mT

    if transpose:
        out = out.transpose(-1, -2)

    return out

# wrapper that manages network to population
# able to receive fitness and employ selection + crossover

class PopulationWrapper(Module):
    def __init__(
        self,
        net: Module,
        pop_size,
        num_selected,
        tournament_size,
        learning_rate = 1e-3,
        init_std_dev = 1e-1
    ):
        super().__init__()
        assert num_selected < pop_size
        assert tournament_size < num_selected

        self.pop_size = pop_size
        self.num_selected = num_selected
        self.tournament_size = tournament_size
        self.num_offsprings = pop_size - num_selected

        self.net = net

        params = dict(net.named_parameters())
        device = next(iter(params.values())).device

        pop_params = {name: (torch.randn((pop_size, *param.shape), device = device) * init_std_dev).requires_grad_() for name, param in params.items()}

        self.param_names = pop_params.keys()
        self.param_values = ParameterList(list(pop_params.values()))

        def _forward(params, data):
            pass

        self.forward_pop_nets = vmap(_forward, in_dims = (0, None))

    @property
    def pop_params(self):
        pass

    def individual(self, id) -> Module:
        pass

    def parameters(self):
        return self.pop_params.values()

    def genetic_algorithm_step_(
        self,
        fitnesses
    ):
        pass

    def forward(
        self,
        data,
        *,
        individual_id = None,
        labels = None,
        return_logits_with_loss = False
    ):
        # if `individual_id` passed in, will forward for only that one network

        pass

# test

if __name__ == '__main__':
    w1 = torch.randn(2, 32, 16)
    w2 = torch.randn(2, 32, 16)

    child = crossover_weights(w1, w2)
    mutated_w1 = mutate_weight(w1)

    assert child.shape == w2.shape
