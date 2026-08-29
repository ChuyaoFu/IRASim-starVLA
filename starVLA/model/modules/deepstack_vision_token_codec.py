"""Multi-tap S-VAE codecs for the Qwen3-VL DeepStack fidelity study.

All variants preserve the 9x12 post-merger grid.  They differ only in whether
the four Qwen visual taps are encoded into one or four 108x96 latent tensors,
and whether the four semantic decoders share parameters.  No variant contains
spatial resampling, learned spatial queries, or an RGB reconstruction branch.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from starVLA.model.modules.shared_vision_token_codec import QwenVisionTransformerBlock


DEEPSTACK_TAP_NAMES = ("deepstack_5", "deepstack_11", "deepstack_17", "final")
DEEPSTACK_STUDY_METHODS = (
    "e1_multi_latent_oracle",
    "e2_final_single_latent",
    "e3_fused_single_latent",
    "e4_fused_shared_decoder",
)


def _qwen_initialize(module: nn.Module, initializer_range: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def _make_2d_rope(
    grid_size: tuple[int, int],
    head_dim: int,
    theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    rotary_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )
    rows = torch.arange(grid_size[0], dtype=torch.float32)
    columns = torch.arange(grid_size[1], dtype=torch.float32)
    row_grid, column_grid = torch.meshgrid(rows, columns, indexing="ij")
    row_freqs = torch.outer(row_grid.reshape(-1), inv_freq)
    column_freqs = torch.outer(column_grid.reshape(-1), inv_freq)
    frequencies = torch.cat((row_freqs, column_freqs), dim=-1)
    embeddings = torch.cat((frequencies, frequencies), dim=-1)
    return embeddings.cos(), embeddings.sin()


class QwenMultiTapSVAEncoder(nn.Module):
    """Encode one, four separate, or four fused Qwen taps."""

    def __init__(
        self,
        input_dim: int,
        token_dim: int,
        tokens_per_view: int,
        grid_size: Sequence[int],
        depth: int,
        num_heads: int,
        projection_hidden_dim: int,
        encoder_mode: str,
        num_taps: int = 4,
        mlp_ratio: float = 4.0,
        rope_theta: float = 10000.0,
        initializer_range: float = 0.02,
        logvar_min: float = -10.0,
        logvar_max: float = 10.0,
    ) -> None:
        super().__init__()
        if encoder_mode not in {"separate", "final", "fused"}:
            raise ValueError(f"Unsupported encoder_mode={encoder_mode!r}")
        self.input_dim = int(input_dim)
        self.token_dim = int(token_dim)
        self.tokens_per_view = int(tokens_per_view)
        self.grid_size = tuple(map(int, grid_size))
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.projection_hidden_dim = int(projection_hidden_dim)
        self.encoder_mode = encoder_mode
        self.num_taps = int(num_taps)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        if math.prod(self.grid_size) != self.tokens_per_view:
            raise ValueError("The encoder never resamples tokens; grid size must equal tokens_per_view")

        intermediate_dim = int(round(self.input_dim * mlp_ratio))
        self.tap_embeddings = nn.Parameter(
            torch.zeros(1, self.num_taps, 1, self.input_dim)
        )
        self.blocks = nn.ModuleList(
            [
                QwenVisionTransformerBlock(
                    hidden_dim=self.input_dim,
                    num_heads=self.num_heads,
                    intermediate_dim=intermediate_dim,
                )
                for _ in range(self.depth)
            ]
        )
        posterior_input_dim = (
            self.input_dim * self.num_taps
            if self.encoder_mode == "fused"
            else self.input_dim
        )
        self.posterior_projection = nn.Sequential(
            nn.Linear(posterior_input_dim, self.projection_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
        )
        self.to_mean = nn.Linear(self.projection_hidden_dim, self.token_dim, bias=True)
        self.to_logvar = nn.Linear(self.projection_hidden_dim, self.token_dim, bias=True)
        rope_cos, rope_sin = _make_2d_rope(
            self.grid_size,
            self.input_dim // self.num_heads,
            rope_theta,
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)
        self.apply(lambda module: _qwen_initialize(module, initializer_range))
        # Start every diagonal-Gaussian posterior at unit variance.  A random
        # log-variance head is especially unstable for the four-tap fused
        # input because exponentiation amplifies an otherwise small fan-in
        # difference between E2 and E3/E4.
        nn.init.zeros_(self.to_logvar.weight)
        nn.init.zeros_(self.to_logvar.bias)
        nn.init.normal_(self.tap_embeddings, mean=0.0, std=initializer_range)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (self.num_taps, self.tokens_per_view, self.input_dim)
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"Expected features [B,{expected}], got {tuple(features.shape)}")
        parameter = self.posterior_projection[0].weight
        features = features.to(device=parameter.device)
        tap_embeddings = self.tap_embeddings.to(dtype=features.dtype)

        if self.encoder_mode == "final":
            hidden = features[:, -1] + tap_embeddings[:, -1]
            for block in self.blocks:
                hidden = block(hidden, self.rope_cos, self.rope_sin)
        else:
            batch_size = features.shape[0]
            hidden = features + tap_embeddings
            hidden = hidden.reshape(
                batch_size * self.num_taps,
                self.tokens_per_view,
                self.input_dim,
            )
            for block in self.blocks:
                hidden = block(hidden, self.rope_cos, self.rope_sin)
            hidden = hidden.reshape(
                batch_size,
                self.num_taps,
                self.tokens_per_view,
                self.input_dim,
            )
            if self.encoder_mode == "fused":
                hidden = hidden.permute(0, 2, 1, 3).reshape(
                    batch_size,
                    self.tokens_per_view,
                    self.num_taps * self.input_dim,
                )
                # Qwen-style linear layers use a fixed initializer std rather
                # than fan-in scaling. Preserve the single-tap activation
                # scale so the fused variants are not disadvantaged solely by
                # concatenating four sources.
                hidden = hidden * (self.num_taps**-0.5)

        posterior_hidden = self.posterior_projection(hidden)
        mean = self.to_mean(posterior_hidden)
        logvar = self.to_logvar(posterior_hidden).clamp(
            self.logvar_min,
            self.logvar_max,
        )
        return mean, logvar


class QwenTapDecoder(nn.Module):
    """One symmetric 96-to-2560 Qwen-style semantic decoder."""

    def __init__(
        self,
        output_dim: int,
        token_dim: int,
        tokens_per_view: int,
        grid_size: Sequence[int],
        depth: int,
        num_heads: int,
        projection_hidden_dim: int,
        mlp_ratio: float = 4.0,
        rope_theta: float = 10000.0,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.token_dim = int(token_dim)
        self.tokens_per_view = int(tokens_per_view)
        self.grid_size = tuple(map(int, grid_size))
        self.num_heads = int(num_heads)
        if math.prod(self.grid_size) != self.tokens_per_view:
            raise ValueError("The decoder never resamples tokens; grid size must equal tokens_per_view")
        intermediate_dim = int(round(self.output_dim * mlp_ratio))
        self.from_latent = nn.Sequential(
            nn.Linear(self.token_dim, int(projection_hidden_dim), bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(projection_hidden_dim), self.output_dim, bias=True),
        )
        self.blocks = nn.ModuleList(
            [
                QwenVisionTransformerBlock(
                    hidden_dim=self.output_dim,
                    num_heads=self.num_heads,
                    intermediate_dim=intermediate_dim,
                )
                for _ in range(int(depth))
            ]
        )
        rope_cos, rope_sin = _make_2d_rope(
            self.grid_size,
            self.output_dim // self.num_heads,
            rope_theta,
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)
        self.apply(lambda module: _qwen_initialize(module, initializer_range))

    def forward(
        self,
        latents: torch.Tensor,
        additive_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        expected = (self.tokens_per_view, self.token_dim)
        if latents.ndim != 3 or tuple(latents.shape[1:]) != expected:
            raise ValueError(f"Expected latents [B,{expected}], got {tuple(latents.shape)}")
        hidden = self.from_latent(latents.to(device=self.from_latent[0].weight.device))
        if additive_embedding is not None:
            hidden = hidden + additive_embedding
        for block in self.blocks:
            hidden = block(hidden, self.rope_cos, self.rope_sin)
        return hidden


class DeepStackSVAEMultiTapCodec(nn.Module):
    """Configurable E1-E4 codec with a diagonal-Gaussian S-VAE posterior."""

    variational = True
    pixel_decoder_enabled = False

    _METHOD_CONFIG = {
        "e1_multi_latent_oracle": ("separate", "independent"),
        "e2_final_single_latent": ("final", "independent"),
        "e3_fused_single_latent": ("fused", "independent"),
        "e4_fused_shared_decoder": ("fused", "shared"),
    }

    def __init__(
        self,
        method: str,
        input_dim: int = 2560,
        token_dim: int = 96,
        tokens_per_view: int = 108,
        grid_size: Sequence[int] = (9, 12),
        depth: int = 3,
        num_heads: int = 16,
        projection_hidden_dim: int = 1024,
        num_taps: int = 4,
        mlp_ratio: float = 4.0,
        sample_posterior: bool = True,
        logvar_min: float = -10.0,
        logvar_max: float = 10.0,
        semantic_mse_weight: float = 1.0,
        semantic_cosine_weight: float = 1.0,
        kl_weight: float = 1.0e-6,
        initializer_range: float = 0.02,
    ) -> None:
        super().__init__()
        if method not in self._METHOD_CONFIG:
            raise ValueError(f"Unknown DeepStack codec method {method!r}")
        self.method = method
        self.codec_type = method
        self.encoder_mode, self.decoder_mode = self._METHOD_CONFIG[method]
        self.input_dim = int(input_dim)
        self.token_dim = int(token_dim)
        self.tokens_per_view = int(tokens_per_view)
        self.grid_size = tuple(map(int, grid_size))
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.projection_hidden_dim = int(projection_hidden_dim)
        self.num_taps = int(num_taps)
        self.latent_count = self.num_taps if self.encoder_mode == "separate" else 1
        self.sample_posterior = bool(sample_posterior)
        self.semantic_mse_weight = float(semantic_mse_weight)
        self.semantic_cosine_weight = float(semantic_cosine_weight)
        self.kl_weight = float(kl_weight)

        self.encoder = QwenMultiTapSVAEncoder(
            input_dim=self.input_dim,
            token_dim=self.token_dim,
            tokens_per_view=self.tokens_per_view,
            grid_size=self.grid_size,
            depth=self.depth,
            num_heads=self.num_heads,
            projection_hidden_dim=self.projection_hidden_dim,
            encoder_mode=self.encoder_mode,
            num_taps=self.num_taps,
            mlp_ratio=mlp_ratio,
            initializer_range=initializer_range,
            logvar_min=logvar_min,
            logvar_max=logvar_max,
        )
        if self.decoder_mode == "independent":
            self.decoders = nn.ModuleList(
                [
                    QwenTapDecoder(
                        output_dim=self.input_dim,
                        token_dim=self.token_dim,
                        tokens_per_view=self.tokens_per_view,
                        grid_size=self.grid_size,
                        depth=self.depth,
                        num_heads=self.num_heads,
                        projection_hidden_dim=self.projection_hidden_dim,
                        mlp_ratio=mlp_ratio,
                        initializer_range=initializer_range,
                    )
                    for _ in range(self.num_taps)
                ]
            )
            self.shared_decoder = None
            self.decoder_tap_embeddings = None
        else:
            self.decoders = nn.ModuleList()
            self.shared_decoder = QwenTapDecoder(
                output_dim=self.input_dim,
                token_dim=self.token_dim,
                tokens_per_view=self.tokens_per_view,
                grid_size=self.grid_size,
                depth=self.depth,
                num_heads=self.num_heads,
                projection_hidden_dim=self.projection_hidden_dim,
                mlp_ratio=mlp_ratio,
                initializer_range=initializer_range,
            )
            self.decoder_tap_embeddings = nn.Parameter(
                torch.randn(1, self.num_taps, 1, self.input_dim) * initializer_range
            )

    @staticmethod
    def _validate_features(features: torch.Tensor, expected: tuple[int, int, int]) -> None:
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"Expected teacher bundle [B,{expected}], got {tuple(features.shape)}")

    def encode_with_posterior(
        self,
        features: torch.Tensor,
        sample_posterior: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._validate_features(
            features,
            (self.num_taps, self.tokens_per_view, self.input_dim),
        )
        mean, logvar = self.encoder(features)
        should_sample = self.training and self.sample_posterior
        if sample_posterior is not None:
            should_sample = bool(sample_posterior)
        latents = (
            mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
            if should_sample
            else mean
        )
        return latents, mean, logvar

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        latents, _, _ = self.encode_with_posterior(features)
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        if self.latent_count == 1:
            expected = (self.tokens_per_view, self.token_dim)
            if latents.ndim != 3 or tuple(latents.shape[1:]) != expected:
                raise ValueError(f"Expected one latent [B,{expected}], got {tuple(latents.shape)}")
        else:
            expected = (self.num_taps, self.tokens_per_view, self.token_dim)
            if latents.ndim != 4 or tuple(latents.shape[1:]) != expected:
                raise ValueError(f"Expected four latents [B,{expected}], got {tuple(latents.shape)}")

        if self.decoder_mode == "independent":
            decoded = []
            for tap_index, decoder in enumerate(self.decoders):
                tap_latent = latents[:, tap_index] if self.latent_count > 1 else latents
                decoded.append(decoder(tap_latent))
            return torch.stack(decoded, dim=1)

        assert self.shared_decoder is not None
        assert self.decoder_tap_embeddings is not None
        batch_size = latents.shape[0]
        repeated = latents[:, None].expand(
            batch_size,
            self.num_taps,
            self.tokens_per_view,
            self.token_dim,
        )
        flat_latents = repeated.reshape(
            batch_size * self.num_taps,
            self.tokens_per_view,
            self.token_dim,
        )
        embeddings = self.decoder_tap_embeddings.expand(batch_size, -1, -1, -1).reshape(
            batch_size * self.num_taps,
            1,
            self.input_dim,
        ).to(dtype=flat_latents.dtype)
        decoded = self.shared_decoder(flat_latents, additive_embedding=embeddings)
        return decoded.reshape(
            batch_size,
            self.num_taps,
            self.tokens_per_view,
            self.input_dim,
        )

    def forward_with_losses(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        latents, mean, logvar = self.encode_with_posterior(features)
        decoded = self.decode(latents)
        teacher = features.detach().float()
        reconstruction = decoded.float()
        per_tap_mse = (reconstruction - teacher).square().mean(dim=(0, 2, 3))
        per_tap_cosine = 1.0 - F.cosine_similarity(
            reconstruction,
            teacher,
            dim=-1,
        ).mean(dim=(0, 2))
        semantic_mse = per_tap_mse.mean()
        semantic_cosine = per_tap_cosine.mean()

        mean_float = mean.float()
        logvar_float = logvar.float()
        kl_elements = -0.5 * (
            1.0 + logvar_float - mean_float.square() - logvar_float.exp()
        )
        # Average over independent latent streams so every stream uses the same
        # per-view LDM KL scale as the single-latent variants.
        if kl_elements.ndim == 4:
            kl = kl_elements.flatten(2).sum(dim=2).mean()
        else:
            kl = kl_elements.flatten(1).sum(dim=1).mean()
        losses = {
            "vision_semantic_mse_loss": semantic_mse,
            "vision_semantic_cosine_loss": semantic_cosine,
            "vision_kl_loss": kl,
            "vision_kl_per_dimension": kl_elements.mean().detach(),
            "vision_pixel_loss": semantic_mse.new_zeros(()),
            "vision_posterior_std": torch.exp(0.5 * logvar_float).mean().detach(),
        }
        for tap_index, tap_name in enumerate(DEEPSTACK_TAP_NAMES):
            losses[f"{tap_name}_mse_loss"] = per_tap_mse[tap_index]
            losses[f"{tap_name}_cosine_loss"] = per_tap_cosine[tap_index]
        losses["vision_codec_loss"] = (
            self.semantic_mse_weight * semantic_mse
            + self.semantic_cosine_weight * semantic_cosine
            + self.kl_weight * kl
        )
        return latents, decoded, losses

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents, decoded, _ = self.forward_with_losses(features)
        return latents, decoded
