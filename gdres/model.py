import numpy as np
import torch
from torch import nn
from sklearn.covariance import LedoitWolf
from .encoder import DEAE
from .reconstruction import CausalTransformer
from .density import ConditionalResidualDensity


class GDReS(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        settings = config["model"]
        dim = int(settings["edge_dim"])
        self.encoder = DEAE(
            config["input_dim"], edge_dim=dim, dropout=settings["edge_dropout"],
            prior_strength=settings["alpha"], effective_history_count_cap=settings["effective_count"],
        )
        self.transformer = CausalTransformer(
            input_dim=dim, transformer_dim=settings["hidden_dim"],
            num_heads=settings["heads"], num_layers=settings["layers"],
            feedforward_dim=settings["feedforward_dim"], dropout=settings["dropout"],
        )
        self.density = None
        self.register_buffer("residual_mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("whitening", torch.eye(dim, dtype=torch.float64))
        self.register_buffer("precision", torch.eye(dim, dtype=torch.float64))
        self.register_buffer("normal_scores", torch.empty((3, 0), dtype=torch.float32))
        self.register_buffer("fusion_weights", torch.tensor([1., 0., 0.], dtype=torch.float64))
        self.register_buffer("threshold", torch.tensor(0., dtype=torch.float64))

    def initialize_density(self, seed):
        settings = self.config["density"]
        self.density = ConditionalResidualDensity(
            self.config["model"]["edge_dim"], self.config["model"]["hidden_dim"],
            condition_dim=settings["condition_dim"], blocks=settings["blocks"],
            hidden_dim=settings["hidden_dim"], scale_clamp=settings["scale_clamp"],
            permutation_seed=int(seed),
        ).to(self.residual_mean.device)

    def reconstruct(self, batch):
        z = self.encoder(
            batch["flow"], batch["src_out_prior"], batch["src_out_count"],
            batch["dst_in_prior"], batch["dst_in_count"],
        )
        output = self.transformer(
            z, padding_mask=~batch["valid_mask"], timestamps=batch["timestamps"],
        )
        return z - output["reconstruction"], output["decoder_hidden"]

    def fit_geometry(self, residual):
        estimator = LedoitWolf(store_precision=True, assume_centered=False, block_size=1024).fit(residual)
        covariance = np.asarray(estimator.covariance_, dtype=np.float64)
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, 1e-6) + 1e-6
        device = self.residual_mean.device
        self.residual_mean.copy_(torch.as_tensor(estimator.location_, dtype=torch.float64, device=device))
        self.whitening.copy_(torch.as_tensor((vectors * values ** -0.5) @ vectors.T, device=device))
        self.precision.copy_(torch.as_tensor((vectors * values ** -1.0) @ vectors.T, device=device))

    def whiten(self, residual):
        return ((residual.to(torch.float64) - self.residual_mean) @ self.whitening).to(torch.float32)

    def raw_scores(self, residual, context):
        centered = residual.to(torch.float64) - self.residual_mean
        magnitude = residual.square().mean(dim=-1)
        geometry = torch.einsum("bi,ij,bj->b", centered, self.precision, centered) / residual.shape[-1]
        density = self.density.nll((centered @ self.whitening).to(torch.float32), context)
        return torch.stack((magnitude, geometry.to(torch.float32), density), dim=-1)

    def evidence(self, raw):
        count = self.normal_scores.shape[1]
        if count == 0:
            raise RuntimeError("Normal-score references have not been fitted.")
        values = []
        for k in range(3):
            ranks = torch.searchsorted(self.normal_scores[k], raw[:, k].contiguous(), right=True)
            values.append(-torch.log((count - ranks.to(torch.float64) + 1.0) / (count + 1.0)))
        return torch.stack(values, dim=-1)

    def forward(self, batch):
        residual, context = self.reconstruct(batch)
        valid = batch["valid_mask"]
        return self.evidence(self.raw_scores(residual[valid], context[valid])) @ self.fusion_weights

    def save(self, path, *, seed, preprocessing):
        payload = {
            "config": self.config, "seed": int(seed), "preprocessing": preprocessing,
            "model": {name: value.detach().cpu() for name, value in self.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device=None):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if device is None:
            name = payload["config"]["device"]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
        model = cls(payload["config"])
        model.initialize_density(payload["seed"])
        model.normal_scores = torch.empty_like(payload["model"]["normal_scores"])
        model.load_state_dict(payload["model"])
        return model.to(device).eval(), payload
