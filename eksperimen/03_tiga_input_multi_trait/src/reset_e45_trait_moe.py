"""Supervised trait-specific experts for E45. Dimensions and routing are local choices."""
import math
import torch
from torch import nn


class TraitMixtureOfExperts(nn.Module):
    """Two shared experts and one private expert per trait, added through zero-start residuals."""

    def __init__(self, width=64, shared_experts=2, number_of_traits=4):
        super().__init__()
        if type(width) is not int or width < 1:
            raise ValueError('MoE width harus bilangan bulat positif.')
        if type(shared_experts) is not int or shared_experts < 1:
            raise ValueError('Jumlah shared expert harus bilangan bulat positif.')
        if type(number_of_traits) is not int or number_of_traits < 1:
            raise ValueError('Jumlah trait harus bilangan bulat positif.')
        self.width = width
        self.number_of_traits = number_of_traits
        self.number_of_choices = shared_experts + 1
        self.shared_experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.GELU()) for _ in range(shared_experts)
        ])
        self.private_experts = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.GELU()) for _ in range(number_of_traits)
        ])
        self.routers = nn.ModuleList([
            nn.Linear(width, self.number_of_choices) for _ in range(number_of_traits)
        ])
        self.residuals = nn.ModuleList([
            nn.Linear(width, width, bias=False) for _ in range(number_of_traits)
        ])
        for router, residual in zip(self.routers, self.residuals):
            nn.init.zeros_(router.weight)
            nn.init.zeros_(router.bias)
            nn.init.zeros_(residual.weight)
        self._capture = None

    def forward(self, states):
        if len(states) != self.number_of_traits:
            raise ValueError('MoE membutuhkan satu hidden state untuk setiap trait.')
        updated = []
        for index, state in enumerate(states):
            if state.ndim != 2 or state.shape[-1] != self.width:
                raise ValueError('Dimensi hidden MoE tidak cocok.')
            experts = [expert(state) for expert in self.shared_experts]
            experts.append(self.private_experts[index](state))
            values = torch.stack(experts, dim=1)
            weights = self.routers[index](state).float().softmax(dim=-1)
            mixed = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=1)
            residual = self.residuals[index](mixed)
            updated.append(state + residual)
            if self._capture is not None:
                self._observe(index, state, residual, weights)
        return updated

    def begin_capture(self):
        self._capture = [
            dict(n=0, weight_sum=torch.zeros(self.number_of_choices, dtype=torch.float64),
                 weight_square_sum=torch.zeros(self.number_of_choices, dtype=torch.float64),
                 weight_min=torch.full((self.number_of_choices,), float('inf'), dtype=torch.float64),
                 weight_max=torch.full((self.number_of_choices,), float('-inf'), dtype=torch.float64),
                 entropy_sum=0., residual_l2_sum=0., hidden_l2_sum=0., ratio_sum=0., zero_hidden_n=0)
            for _ in range(self.number_of_traits)
        ]

    @torch.no_grad()
    def _observe(self, index, state, residual, weights):
        record = self._capture[index]
        weights = weights.detach().double().cpu()
        hidden_norm = state.detach().float().norm(dim=-1).double().cpu()
        residual_norm = residual.detach().float().norm(dim=-1).double().cpu()
        ratio = torch.where(hidden_norm > 0, residual_norm / hidden_norm.clamp_min(1e-12), 0.)
        record['n'] += len(state)
        record['weight_sum'] += weights.sum(dim=0)
        record['weight_square_sum'] += weights.square().sum(dim=0)
        record['weight_min'] = torch.minimum(record['weight_min'], weights.amin(dim=0))
        record['weight_max'] = torch.maximum(record['weight_max'], weights.amax(dim=0))
        record['entropy_sum'] += float(-(weights * weights.clamp_min(1e-12).log()).sum())
        record['residual_l2_sum'] += float(residual_norm.sum())
        record['hidden_l2_sum'] += float(hidden_norm.sum())
        record['ratio_sum'] += float(ratio.sum())
        record['zero_hidden_n'] += int((hidden_norm == 0).sum())

    def end_capture(self, trait_names):
        if self._capture is None or len(trait_names) != self.number_of_traits:
            raise ValueError('Mulai capture MoE dengan daftar trait yang sesuai.')
        rows = []
        for index, (name, record) in enumerate(zip(trait_names, self._capture)):
            count = record['n']
            if count == 0:
                raise ValueError('Capture MoE belum memiliki prediksi.')
            means = record['weight_sum'] / count
            variances = (record['weight_square_sum'] / count - means.square()).clamp_min(0.)
            for expert in range(self.number_of_choices):
                rows.append({
                    'trait': name,
                    'expert': f'shared_{expert+1}' if expert < self.number_of_choices-1 else f'private_{name}',
                    'n': count,
                    'weight_mean': float(means[expert]),
                    'weight_std': math.sqrt(float(variances[expert])),
                    'weight_min': float(record['weight_min'][expert]),
                    'weight_max': float(record['weight_max'][expert]),
                    'router_entropy_mean': record['entropy_sum'] / count,
                    'hidden_l2_mean': record['hidden_l2_sum'] / count,
                    'residual_l2_mean': record['residual_l2_sum'] / count,
                    'residual_to_hidden_l2_mean': record['ratio_sum'] / count,
                    'zero_hidden_n': record['zero_hidden_n'],
                    'residual_weight_norm': float(self.residuals[index].weight.detach().float().norm().cpu()),
                })
        self._capture = None
        return rows
