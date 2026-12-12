from __future__ import annotations
import torch
from torch import nn

class DEAE(nn.Module):

    def __init__(self, input_dim: int, *, edge_dim: int, dropout: float, prior_strength: float=8.0, effective_history_count_cap: int=64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.edge_dim = int(edge_dim)
        self.prior_strength = float(prior_strength)
        cap = int(effective_history_count_cap)
        if cap <= 0 or float(effective_history_count_cap) != float(cap):
            raise ValueError('effective_history_count_cap must be a positive integer.')
        self.effective_history_count_cap = cap
        self.fc_neigh = nn.Linear(input_dim, input_dim)
        self.fc_edge = nn.Linear(2 * input_dim, edge_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(float(dropout))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.fc_neigh.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)

    def temporary_profile(self, prior_profile: torch.Tensor, current_flow: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        denominator = self.effective_history_count(count) + self.prior_strength
        return (prior_profile * denominator.unsqueeze(-1) + current_flow) / (denominator + 1.0).unsqueeze(-1)

    def effective_history_count(self, count: torch.Tensor) -> torch.Tensor:
        count = count.clamp_min(0.0)
        return count.clamp_max(float(self.effective_history_count_cap))

    def forward(self, current_flow: torch.Tensor, src_out_prior: torch.Tensor, src_out_count: torch.Tensor, dst_in_prior: torch.Tensor, dst_in_count: torch.Tensor) -> torch.Tensor:
        src_tmp = self.temporary_profile(src_out_prior, current_flow, src_out_count)
        dst_tmp = self.temporary_profile(dst_in_prior, current_flow, dst_in_count)
        src_hidden = self.relu(self.fc_neigh(src_tmp))
        dst_hidden = self.relu(self.fc_neigh(dst_tmp))
        return self.dropout(self.fc_edge(torch.cat((src_hidden, dst_hidden), dim=-1)))
