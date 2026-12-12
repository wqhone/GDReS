import math
import torch
from torch import nn

class ContextConditioner(nn.Sequential):

    def __init__(self, input_dim: int, output_dim: int=64) -> None:
        super().__init__(nn.Linear(input_dim, output_dim), nn.GELU(), nn.LayerNorm(output_dim))

class ConditionalAffineCoupling(nn.Module):

    def __init__(self, dimension: int, condition_dim: int, hidden_dim: int, mask: torch.Tensor, scale_clamp: float) -> None:
        super().__init__()
        mask = mask.bool()
        if mask.numel() != dimension or not mask.any() or mask.all():
            raise ValueError('Coupling mask must make a non-empty two-way split.')
        self.register_buffer('mask', mask, persistent=True)
        self.scale_clamp = float(scale_clamp)
        input_dim = int(mask.sum()) + condition_dim
        output_dim = 2 * int((~mask).sum())
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, values: torch.Tensor, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fixed = values[:, self.mask]
        changed = values[:, ~self.mask]
        scale_raw, shift = self.network(torch.cat((fixed, condition), dim=-1)).chunk(2, dim=-1)
        scale = self.scale_clamp * torch.tanh(scale_raw)
        result = values.clone()
        result[:, ~self.mask] = changed * torch.exp(scale) + shift
        return (result, scale.sum(dim=-1))

class ConditionalResidualDensity(nn.Module):

    def __init__(self, residual_dim: int, context_dim: int, *, condition_dim: int=64, blocks: int=6, hidden_dim: int=256, scale_clamp: float=2.0, permutation_seed: int=0) -> None:
        super().__init__()
        self.residual_dim = int(residual_dim)
        self.conditioner = ContextConditioner(context_dim, condition_dim)
        modules = []
        generator = torch.Generator().manual_seed(int(permutation_seed))
        for index in range(blocks):
            mask = (torch.arange(residual_dim) + index) % 2 == 0
            modules.append(ConditionalAffineCoupling(residual_dim, condition_dim, hidden_dim, mask, scale_clamp))
            self.register_buffer(f'permutation_{index}', torch.randperm(residual_dim, generator=generator), persistent=True)
        self.couplings = nn.ModuleList(modules)

    def transform(self, whitened_residual: torch.Tensor, frozen_context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        condition = self.conditioner(frozen_context)
        values = whitened_residual
        log_det = torch.zeros(len(values), dtype=values.dtype, device=values.device)
        for index, coupling in enumerate(self.couplings):
            values, block_log_det = coupling(values, condition)
            values = values[:, getattr(self, f'permutation_{index}')]
            log_det = log_det + block_log_det
        return (values, log_det, condition)

    def nll(self, whitened_residual: torch.Tensor, frozen_context: torch.Tensor):
        latent, log_det, condition = self.transform(whitened_residual, frozen_context)
        base_log_prob = -0.5 * (latent.square() + math.log(2.0 * math.pi)).sum(dim=-1)
        nll = -(base_log_prob + log_det) / self.residual_dim
        return nll
