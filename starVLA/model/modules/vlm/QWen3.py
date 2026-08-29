# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from starVLA.model.tools import has_flash_attn  # unified flash-attn detection (GPU / NPU)
from starVLA.training.trainer_utils import initialize_overwatch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast

from starVLA.model.modules.shared_vision_token_codec import (
    PSVAESharedVisionTokenCodec,
    SharedVisionTokenCodec,
    SharedVisionTokenSpec,
)

logger = initialize_overwatch(__name__)

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

_ACTION_TOKEN_MIN = 151669  # how can we know this range? check how you add fast tokens into VLM
_ACTION_TOKEN_MAX = (
    153716  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
)


import torch.nn as nn


class _QWen3_VL_Interface(nn.Module):
    """
    This exists because of the diversity of VLMs, so we encapsulate the changes here.
    Lightweight wrapper around Qwen3-VL (Qwen3VLForConditionalGeneration).

    Purpose:
        - Unify interface with other VLM backends (CausalLM-like usage).
        - Centralize preprocessing (tokenization + multimodal packing).
        - Provide consistent forward / generate signatures.

    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        """
        Initialize the Qwen3-VL wrapper.
        Following https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct

        """
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct")
        shared_cfg = qwenvl_config.get("shared_token_space", {}) or {}
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")
        enable_grad_ckpt = bool(qwenvl_config.get("enable_gradient_checkpointing", False))
        # Fallback to sdpa if flash_attention_2 is requested but flash_attn is not installed
        if attn_implementation == "flash_attention_2":
            if not has_flash_attn():
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            ignore_mismatched_sizes=True, # resize image no longer needed? @TODO check bug
        )
        # Keep the checkpoint's official dynamic-resolution pixel budget.
        # TokenWorld controls only the aspect-preserving input resize; it does
        # not override Qwen's min/max pixel policy.
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        # `trainer.gradient_checkpointing` is not consumed by the Qwen wrapper.
        # Wire the framework-level flag to the underlying HF model so language-
        # backbone fine-tuning does not retain every decoder activation.
        if enable_grad_ckpt:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                print("[Qwen3-VL] gradient_checkpointing ENABLED (use_reentrant=False)", flush=True)
            except Exception as exc:
                print(f"[Qwen3-VL] failed to enable gradient_checkpointing: {exc}", flush=True)

        self.model = model
        self.processor = processor
        self.config = config

        # alin qwen3 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # Optional TokenWorld token-space bottleneck.  It is disabled by
        # default, so upstream StarVLA behaviour remains unchanged.
        self.shared_vision_tokens_enabled = bool(shared_cfg.get("enabled", False))
        self.shared_vision_codec = None
        self._shared_cfg = shared_cfg
        self._shared_codec_type = "disabled"
        self._last_shared_vision_auxiliary_losses = {}
        self._shared_vision_semantic_pretraining = False
        if self.shared_vision_tokens_enabled:
            merged_hidden_dim = int(
                getattr(self.model.config.vision_config, "out_hidden_size", self.model.config.hidden_size)
            )
            codec_type = str(shared_cfg.get("codec_type", "legacy_mlp")).lower()
            if codec_type in {"legacy", "legacy_mlp", "mlp"}:
                self.shared_vision_codec = SharedVisionTokenCodec(
                    input_dim=merged_hidden_dim,
                    token_dim=int(shared_cfg.get("token_dim", 256)),
                    tokens_per_view=int(shared_cfg.get("tokens_per_view", 16)),
                    mlp_ratio=float(shared_cfg.get("mlp_ratio", 2.0)),
                )
                self._shared_codec_type = "legacy_mlp"
            elif codec_type in {"ps_vae", "psvae"}:
                image_size = shared_cfg.get("image_size", [224, 224])
                vision_cfg = self.model.config.vision_config
                native_tokens = (
                    (int(image_size[0]) // int(vision_cfg.patch_size))
                    * (int(image_size[1]) // int(vision_cfg.patch_size))
                    // (int(vision_cfg.spatial_merge_size) ** 2)
                )
                ps_cfg = shared_cfg.get("ps_vae", {}) or {}
                loss_cfg = ps_cfg.get("loss", {}) or {}
                pixel_cfg = ps_cfg.get("pixel_decoder", {}) or {}
                self.shared_vision_codec = PSVAESharedVisionTokenCodec(
                    input_dim=merged_hidden_dim,
                    token_dim=int(shared_cfg.get("token_dim", 96)),
                    tokens_per_view=int(shared_cfg.get("tokens_per_view", 16)),
                    native_tokens_per_view=int(ps_cfg.get("native_tokens_per_view", native_tokens)),
                    model_dim=int(ps_cfg.get("model_dim", 384)),
                    depth=int(ps_cfg.get("depth", 3)),
                    num_heads=int(ps_cfg.get("num_heads", 8)),
                    mlp_ratio=float(ps_cfg.get("mlp_ratio", 4.0)),
                    dropout=float(ps_cfg.get("dropout", 0.0)),
                    variational=bool(ps_cfg.get("variational", True)),
                    sample_posterior=bool(ps_cfg.get("sample_posterior", True)),
                    logvar_min=float(ps_cfg.get("logvar_min", -10.0)),
                    logvar_max=float(ps_cfg.get("logvar_max", 10.0)),
                    pixel_decoder=bool(pixel_cfg.get("enabled", True)),
                    pixel_output_size=pixel_cfg.get("output_size", 112),
                    pixel_decoder_channels=int(pixel_cfg.get("channels", 128)),
                    semantic_mse_weight=float(loss_cfg.get("semantic_mse", 1.0)),
                    semantic_cosine_weight=float(loss_cfg.get("semantic_cosine", 1.0)),
                    kl_weight=float(loss_cfg.get("kl", 1.0e-6)),
                    pixel_weight=float(loss_cfg.get("pixel", 0.1)),
                )
                self._shared_codec_type = "ps_vae"
            else:
                raise ValueError(
                    f"Unknown shared_token_space.codec_type={codec_type!r}; "
                    "expected 'legacy_mlp' or 'ps_vae'"
                )
            codec_checkpoint = shared_cfg.get("checkpoint", None)
            if codec_checkpoint:
                self.load_shared_vision_codec(codec_checkpoint)

        # only for fast base model
        if "-Action" in model_id:
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX

    def forward(
        self,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass delegating to underlying Qwen2.5-VL backbone.
        """

        self._last_shared_vision_auxiliary_losses = {}
        if self.shared_vision_tokens_enabled and (
            kwargs.get("pixel_values") is not None or kwargs.get("shared_vision_tokens") is not None
        ):
            kwargs = self._prepare_shared_token_forward(kwargs)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(
                **kwargs,
            )

        return outputs

    def generate(
        self,
        **kwargs,
    ):
        """
        High-level generation interface (auto-regressive decoding), optionally vision-conditioned.

        Args:
            **kwargs: fully follow raw model.generate() signature.
        Returns:
            GenerateOutput | Model-dependent generation return.
        """
        self._last_shared_vision_auxiliary_losses = {}
        if self.shared_vision_tokens_enabled and (
            kwargs.get("pixel_values") is not None or kwargs.get("shared_vision_tokens") is not None
        ):
            kwargs = self._prepare_shared_token_forward(kwargs, for_generation=True)

        with torch.autocast("cuda", dtype=torch.float16):
            generation_output = self.model.generate(
                **kwargs,
            )
        return generation_output

    @property
    def shared_vision_token_spec(self) -> dict | None:
        """Machine-readable contract used by TokenWorld and policy adapters."""
        if self.shared_vision_codec is None:
            return None
        vision_cfg = self.model.config.vision_config
        image_size = self._shared_cfg.get("image_size", None)
        image_size = tuple(image_size) if image_size is not None else None
        native_tokens = None
        if image_size is not None:
            height, width = image_size
            patch = int(vision_cfg.patch_size)
            merge = int(vision_cfg.spatial_merge_size)
            native_tokens = (height // patch) * (width // patch) // (merge**2)
        return SharedVisionTokenSpec(
            encoder_model=str(self._shared_cfg.get("encoder_model", self._model_id)),
            vision_hidden_dim=int(vision_cfg.hidden_size),
            merged_hidden_dim=int(
                getattr(vision_cfg, "out_hidden_size", self.model.config.text_config.hidden_size)
            ),
            patch_size=int(vision_cfg.patch_size),
            spatial_merge_size=int(vision_cfg.spatial_merge_size),
            tokens_per_view=self.shared_vision_codec.tokens_per_view,
            token_dim=self.shared_vision_codec.token_dim,
            image_size=image_size,
            native_tokens_per_view=native_tokens,
            codec_type=self._shared_codec_type,
            variational=bool(getattr(self.shared_vision_codec, "variational", False)),
            pixel_decoder=bool(getattr(self.shared_vision_codec, "pixel_decoder_enabled", False)),
            codec_version=2 if self._shared_codec_type == "ps_vae" else 1,
            codec_model_dim=getattr(self.shared_vision_codec, "model_dim", None),
            codec_depth=getattr(self.shared_vision_codec, "depth", None),
            exported_posterior="mean" if self._shared_codec_type == "ps_vae" else "deterministic",
        ).to_dict()

    @property
    def _model_id(self) -> str:
        return str(self.config.framework.qwenvl.get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct"))

    def _native_image_token_counts(self, image_grid_thw: torch.Tensor) -> list[int]:
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required for shared vision tokens")
        merge = int(self.model.config.vision_config.spatial_merge_size)
        return [int(grid.prod().item()) // (merge**2) for grid in image_grid_thw]

    def _image_counts_per_sample(self, input_ids: torch.Tensor) -> list[int]:
        vision_start_id = int(self.model.config.vision_start_token_id)
        image_token_id = int(self.model.config.image_token_id)
        counts = []
        for row in input_ids:
            starts = torch.nonzero(row == vision_start_id, as_tuple=False).flatten()
            counts.append(sum(int(index + 1 < row.numel() and row[index + 1] == image_token_id) for index in starts))
        return counts

    @staticmethod
    def _split_flat_features(flat: torch.Tensor, counts: list[int]) -> list[torch.Tensor]:
        if int(sum(counts)) != int(flat.shape[0]):
            raise ValueError(f"Image feature count mismatch: expected {sum(counts)}, got {flat.shape[0]}")
        return list(torch.split(flat, counts, dim=0))

    def _get_per_view_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Normalize transformers 4.57+ Qwen3-VL image-feature return types."""
        assert self.shared_vision_codec is not None
        visual = self.model.model.visual
        vision_is_frozen = not any(parameter.requires_grad for parameter in visual.parameters())
        context = torch.no_grad() if vision_is_frozen else nullcontext()
        with context:
            output = self.model.get_image_features(pixel_values, image_grid_thw)

        native_counts = self._native_image_token_counts(image_grid_thw)
        # transformers 4.57 returns ``(tuple[Tensor], deepstack_features)``.
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], (tuple, list)):
            return list(output[0])
        # Newer transformers returns BaseModelOutputWithDeepstackFeatures.
        if hasattr(output, "pooler_output"):
            pooled = output.pooler_output
            if isinstance(pooled, (tuple, list)):
                return list(pooled)
            return self._split_flat_features(pooled, native_counts)
        if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            # Some intermediate versions return a flat tensor as item zero.
            if len(output) == len(native_counts) and all(torch.is_tensor(item) for item in output):
                return list(output)
            return self._split_flat_features(output[0], native_counts)
        if torch.is_tensor(output):
            return self._split_flat_features(output, native_counts)
        raise TypeError(f"Unsupported Qwen3-VL image feature return type: {type(output)!r}")

    def _flatten_shared_tokens(self, tokens, expected_views: int) -> torch.Tensor:
        if isinstance(tokens, dict):
            tokens = tokens.get("tokens")
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(tokens)
        if tokens.ndim == 4:
            tokens = tokens.flatten(0, 1)
        if tokens.ndim != 3:
            raise ValueError(
                "shared_vision_tokens must be [B, V, T, D] or [B*V, T, D], "
                f"got {tuple(tokens.shape)}"
            )
        if tokens.shape[0] != expected_views:
            raise ValueError(f"Expected {expected_views} encoded views, got {tokens.shape[0]}")
        codec_parameter = next(self.shared_vision_codec.parameters())
        return tokens.to(device=codec_parameter.device, dtype=codec_parameter.dtype)

    def extract_shared_vision_tokens(self, qwen_inputs: dict) -> dict:
        """Encode RGB inputs into the policy-agnostic TokenWorld token space."""
        if self.shared_vision_codec is None:
            raise RuntimeError("framework.qwenvl.shared_token_space.enabled must be true")
        pixel_values = qwen_inputs.get("pixel_values")
        image_grid_thw = qwen_inputs.get("image_grid_thw")
        input_ids = qwen_inputs.get("input_ids")
        if pixel_values is None or image_grid_thw is None or input_ids is None:
            raise ValueError("pixel_values, image_grid_thw and input_ids are required to extract shared tokens")

        per_view_features = self._get_per_view_image_features(pixel_values, image_grid_thw)
        tokens = self.shared_vision_codec.encode(per_view_features)
        image_counts = self._image_counts_per_sample(input_ids)
        if not image_counts or len(set(image_counts)) != 1:
            raise ValueError(f"Each sample must contain the same number of views, got {image_counts}")
        batch_size, views = len(image_counts), image_counts[0]
        if batch_size * views != tokens.shape[0]:
            raise ValueError(
                f"Prompt describes {batch_size * views} images but encoder returned {tokens.shape[0]} views"
            )
        return {
            "tokens": tokens.reshape(batch_size, views, tokens.shape[1], tokens.shape[2]),
            "image_grid_thw": image_grid_thw,
            "spec": self.shared_vision_token_spec,
        }

    def _prepare_shared_token_forward(self, kwargs: dict, for_generation: bool = False) -> dict:
        """Replace RGB pixels with codec-round-tripped or externally supplied tokens."""
        if self.shared_vision_codec is None:
            raise RuntimeError("Shared-token forward requested while the codec is disabled")
        prepared = dict(kwargs)
        shared_tokens = prepared.pop("shared_vision_tokens", None)
        pixel_targets = prepared.pop("shared_pixel_targets", None)
        image_grid_thw = prepared.get("image_grid_thw")
        input_ids = prepared.get("input_ids")
        if image_grid_thw is None or input_ids is None:
            raise ValueError("input_ids and image_grid_thw are required for shared-token forward")

        native_counts = self._native_image_token_counts(image_grid_thw)
        if shared_tokens is None:
            per_view_features = self._get_per_view_image_features(prepared["pixel_values"], image_grid_thw)
            if isinstance(self.shared_vision_codec, PSVAESharedVisionTokenCodec) and self.training:
                shared_tokens, decoded, auxiliary_losses = self.shared_vision_codec.forward_with_auxiliary_losses(
                    per_view_features,
                    pixel_targets=pixel_targets,
                    detach_pixel_latent=self._shared_vision_semantic_pretraining,
                )
                self._last_shared_vision_auxiliary_losses = auxiliary_losses
            else:
                shared_tokens = self.shared_vision_codec.encode(per_view_features)
                decoded = self.shared_vision_codec.decode(shared_tokens, native_counts)
        else:
            shared_tokens = self._flatten_shared_tokens(shared_tokens, len(native_counts))
            decoded = self.shared_vision_codec.decode(shared_tokens, native_counts)
        decoded_flat = torch.cat(decoded, dim=0)

        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        decoded_flat = decoded_flat.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.model.model.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            image_features=decoded_flat,
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, decoded_flat)

        attention_mask = prepared.get("attention_mask")
        try:
            position_ids, _ = self.model.model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=prepared.get("video_grid_thw"),
                attention_mask=attention_mask,
            )
            prepared["position_ids"] = position_ids
        except TypeError:
            # Future Qwen3-VL releases may compute position ids internally from
            # input_ids/mm_token_type_ids.  The embeddings remain valid.
            pass

        prepared["inputs_embeds"] = inputs_embeds
        prepared["pixel_values"] = None
        prepared["pixel_values_videos"] = None
        if not for_generation:
            prepared["input_ids"] = None
        return prepared

    def attach_shared_vision_auxiliary_losses(self, output: dict) -> dict:
        """Attach PS-VAE losses to a policy output without changing VLM outputs."""
        if not self._last_shared_vision_auxiliary_losses:
            return output
        combined = dict(output)
        combined.update(self._last_shared_vision_auxiliary_losses)
        return combined

    def set_shared_vision_semantic_pretraining(self, enabled: bool) -> None:
        """Match PS-VAE stage 1 by detaching RGB gradients from the latent."""
        self._shared_vision_semantic_pretraining = bool(enabled)

    @staticmethod
    def _image_to_rgb_tensor(image, output_size: int | tuple[int, int] | list[int]) -> torch.Tensor:
        """Convert PIL/numpy/torch images to a [3,H,W] float tensor in [0,1]."""
        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            if torch.is_tensor(image):
                array = image.detach().cpu().numpy()
            else:
                array = np.asarray(image)
            if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
                array = np.moveaxis(array, 0, -1)
            if array.dtype != np.uint8:
                array = np.asarray(array, dtype=np.float32)
                if array.size and float(array.max()) <= 1.0:
                    array = array * 255.0
                array = np.clip(array, 0.0, 255.0).astype(np.uint8)
            pil_image = Image.fromarray(array).convert("RGB")
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        if isinstance(output_size, int):
            output_height = output_width = int(output_size)
        else:
            if len(output_size) != 2:
                raise ValueError(f"output_size must be an int or [height,width], got {output_size}")
            output_height, output_width = map(int, output_size)
        pil_image = pil_image.resize((output_width, output_height), resampling)
        array = np.array(pil_image, dtype=np.float32, copy=True) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def _build_shared_pixel_targets(self, images) -> torch.Tensor | None:
        codec = self.shared_vision_codec
        if not isinstance(codec, PSVAESharedVisionTokenCodec) or not codec.pixel_decoder_enabled:
            return None
        flattened = [
            self._image_to_rgb_tensor(image, codec.pixel_output_size)
            for sample_images in images
            for image in sample_images
        ]
        if not flattened:
            return None
        return torch.stack(flattened, dim=0)

    def build_qwenvl_inputs_from_shared_tokens(
        self,
        shared_vision_tokens: torch.Tensor,
        instructions: list[str],
        image_size: tuple[int, int] = (224, 224),
        solutions=None,
    ):
        """Build a direct-token policy input without running the vision encoder.

        Dummy images are used only to let the official processor build the
        correct multimodal placeholders and RoPE grid.  Their pixel tensors are
        discarded by ``forward``.
        """
        from PIL import Image

        if shared_vision_tokens.ndim != 4:
            raise ValueError("Expected shared_vision_tokens with shape [B, V, T, D]")
        batch_size, views = shared_vision_tokens.shape[:2]
        if len(instructions) != batch_size:
            raise ValueError(f"Got {len(instructions)} instructions for batch size {batch_size}")
        if len(image_size) != 2:
            raise ValueError(f"image_size must be [height,width], got {image_size}")
        image_height, image_width = map(int, image_size)
        dummy = Image.new("RGB", (image_width, image_height))
        inputs = self.build_qwenvl_inputs(
            images=[[dummy] * views for _ in range(batch_size)],
            instructions=instructions,
            solutions=solutions,
        )
        inputs["shared_vision_tokens"] = shared_vision_tokens
        return inputs

    def build_action_inputs(self, examples: list[dict], instructions: list[str], solutions=None):
        """Common RGB/direct-token input builder for all Qwen StarVLA policies."""
        has_shared_tokens = ["shared_vision_tokens" in example for example in examples]
        if any(has_shared_tokens) and not all(has_shared_tokens):
            raise ValueError("A batch cannot mix RGB-only and shared-token examples")
        if all(has_shared_tokens):
            tokens = [torch.as_tensor(example["shared_vision_tokens"]) for example in examples]
            shared_tokens = torch.stack(tokens, dim=0)
            image_size = self._shared_cfg.get("image_size")
            if image_size is None:
                image_size = self.config.datasets.vla_data.get("obs_image_size", [224, 224])
            return self.build_qwenvl_inputs_from_shared_tokens(
                shared_tokens,
                instructions,
                image_size=tuple(image_size),
                solutions=solutions,
            )
        images = [example["image"] for example in examples]
        inputs = self.build_qwenvl_inputs(
            images=images,
            instructions=instructions,
            solutions=solutions,
        )
        if self.training and self._shared_codec_type == "ps_vae":
            pixel_targets = self._build_shared_pixel_targets(images)
            if pixel_targets is not None:
                inputs["shared_pixel_targets"] = pixel_targets
        return inputs

    def save_shared_vision_codec(self, path: str | Path) -> None:
        if self.shared_vision_codec is None:
            raise RuntimeError("Shared vision codec is disabled")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": self.shared_vision_codec.state_dict(), "spec": self.shared_vision_token_spec},
            path,
        )

    def load_shared_vision_codec(self, path: str | Path, strict: bool = True) -> None:
        if self.shared_vision_codec is None:
            raise RuntimeError("Shared vision codec is disabled")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        checkpoint_spec = payload.get("spec") or {}
        checkpoint_type = str(checkpoint_spec.get("codec_type", "legacy_mlp"))
        if checkpoint_type != self._shared_codec_type:
            raise ValueError(
                f"Codec checkpoint type {checkpoint_type!r} does not match configured "
                f"type {self._shared_codec_type!r}"
            )
        self.shared_vision_codec.load_state_dict(payload["state_dict"], strict=strict)

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        """
        Build model inputs from raw data (images + instructions + optional solutions).
        Follow Oficial Qwen3-VL Instruct format: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
        """

        # Create messages: one message per sample
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions):
            outcome_cfg = self.config.datasets.vla_data.get("outcome_conditioning", {}) or {}
            if bool(outcome_cfg.get("enabled", False)) and "Trajectory outcome:" not in instruction:
                desired_outcome = str(outcome_cfg.get("inference_outcome", "success"))
                instruction = f"{instruction}\nTrajectory outcome: {desired_outcome}."
            content = [{"type": "image", "image": img} for img in imgs]

            if "CoT_prompt" in self.config.datasets.vla_data:  # If using a grounding prompt to task
                CoT_prompt = self.config.datasets.vla_data.get("CoT_prompt", "")
                prompt = CoT_prompt.replace("{instruction}", instruction)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            msg = [{"role": "user", "content": content}]

            if solutions is not None:
                solution = solutions[len(messages)]
                msg.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})
            messages.append(msg)

        # Preparation for inference

        batch_inputs = self.processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )

        # if solutions, mask out the solution tokens in labels
        if solutions is not None:  #  here only for fast_tokenizer now.
            action_token_min = _ACTION_TOKEN_MIN  # how can we know this range? --> we has other way for this, but is slower see qwenhelix branch
            action_token_max = _ACTION_TOKEN_MAX  # here only for fast_tokenizer, see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md
            labels = batch_inputs["input_ids"].clone()
            # For each sequence in the batch, find the first occurrence of an action token.
            for i in range(labels.size(0)):
                seq = labels[i]
                # Create a mask for tokens within the action token range.
                mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
                nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)
                if nonzero_indices.numel() > 0:
                    first_action_index = nonzero_indices[0].item()
                    # Mask out all tokens before the first action token.
                    seq[:first_action_index] = IGNORE_INDEX
                else:
                    # If no action token is found, mask the entire sequence.
                    seq[:] = IGNORE_INDEX
                    RuntimeWarning(
                        "action token are on in yout tokenizer, plz see starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md."
                    )

            labels[labels == self.processor.tokenizer.pad_token_id] = -100  ## mask out pad tokens as well
            batch_inputs["labels"] = labels

        return batch_inputs.to(self.model.device)


if __name__ == "__main__":
    import argparse
    import os

    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy
        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    cfg = OmegaConf.load(args.config_yaml)

    cfg.framework.qwenvl.base_vlm = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"
    qwen_vl = _QWen3_VL_Interface(cfg)
    pass
