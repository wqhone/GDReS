from __future__ import annotations
import torch
from torch import nn

class CausalTransformer(nn.Module):

    def __init__(self, *, input_dim: int, transformer_dim: int, num_heads: int, num_layers: int, feedforward_dim: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.input_projection = nn.Linear(input_dim, transformer_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=transformer_dim, nhead=num_heads, dim_feedforward=feedforward_dim, dropout=dropout, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        decoder_layer = nn.TransformerDecoderLayer(d_model=transformer_dim, nhead=num_heads, dim_feedforward=feedforward_dim, dropout=dropout, activation='gelu', batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(transformer_dim, input_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def causal_mask(self, length: int, device: torch.device, timestamps: torch.Tensor | None=None, *, expand_heads: bool=True) -> torch.Tensor:
        if timestamps is None:
            return torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)
        if timestamps.ndim != 2 or timestamps.size(1) != length:
            raise ValueError('timestamps must have shape [batch, sequence].')
        query_time = timestamps.unsqueeze(2)
        key_time = timestamps.unsqueeze(1)
        blocked = key_time >= query_time
        diagonal = torch.eye(length, device=device, dtype=torch.bool).unsqueeze(0)
        blocked = blocked & ~diagonal
        return blocked.repeat_interleave(self.num_heads, dim=0) if expand_heads else blocked

    def compact_attention_mask(self, values: torch.Tensor, timestamps: torch.Tensor | None, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if timestamps is not None and timestamps.shape != values.shape[:2]:
            raise ValueError('timestamps must match the window batch and length.')
        if padding_mask is not None and padding_mask.shape != values.shape[:2]:
            raise ValueError('padding_mask must match the window batch and length.')
        blocked = self.causal_mask(values.size(1), values.device, timestamps, expand_heads=False)
        if padding_mask is not None:
            if blocked.ndim == 2:
                blocked = blocked.unsqueeze(0)
            blocked = blocked | padding_mask.bool().unsqueeze(1)
        if blocked.ndim == 3:
            if torch.equal(blocked, blocked[:1].expand_as(blocked)):
                blocked = blocked[0].clone()
            else:
                blocked = blocked.repeat_interleave(self.num_heads, dim=0)
        return torch.zeros_like(blocked, dtype=values.dtype).masked_fill_(blocked, float('-inf'))

    def forward(self, values: torch.Tensor, *, padding_mask: torch.Tensor | None=None, timestamps: torch.Tensor | None=None) -> dict[str, torch.Tensor]:
        hidden = self.input_projection(values)
        if not self.training and (not torch.is_grad_enabled()):
            mask = self.compact_attention_mask(hidden, timestamps, padding_mask)
            padding_mask = None
        else:
            mask = self.causal_mask(hidden.size(1), hidden.device, timestamps)
            if padding_mask is not None:
                padding_mask = padding_mask.bool()
        memory = self.encoder(hidden, mask=mask, src_key_padding_mask=padding_mask)
        decoded = self.decoder(hidden, memory, tgt_mask=mask, memory_mask=mask, tgt_key_padding_mask=padding_mask, memory_key_padding_mask=padding_mask)
        return {'reconstruction': self.output_projection(decoded), 'decoder_hidden': decoded}
