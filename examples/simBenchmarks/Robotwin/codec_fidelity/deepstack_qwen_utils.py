"""Prompt and full-DeepStack injection helpers for frozen Qwen evaluation."""

from __future__ import annotations

import torch


def robot_prompt(task: str, outcome: str) -> str:
    readable_task = task.replace("_", " ")
    return f"Perform the robot manipulation task: {readable_task}. Trajectory outcome: {outcome}."


def build_qwen_template(processor, images: list, instruction: str) -> dict:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": instruction})
    messages = [[{"role": "user", "content": content}]]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        padding=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


@torch.inference_mode()
def fresh_qwen_feature_bundle(model, template: dict, device: torch.device) -> torch.Tensor:
    """Return the four native Qwen taps as ``[views,4,tokens,dim]``.

    This intentionally uses the pixel tensor from the same chat template as
    the raw reference call.  It is used by the identity gate to distinguish a
    wrong DeepStack injection topology from harmless BF16 batch-size drift in
    an offline cache generated with a larger image batch.
    """
    pixel_values = template["pixel_values"].to(
        device=device,
        dtype=model.model.visual.dtype,
    )
    image_grid_thw = template["image_grid_thw"].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        final_features, deepstack_features = model.get_image_features(
            pixel_values,
            image_grid_thw,
        )
    final_features = list(final_features)
    if len(deepstack_features) != 3:
        raise ValueError(f"Expected three DeepStack taps, got {len(deepstack_features)}")
    native_counts = [int(feature.shape[0]) for feature in final_features]
    split_deepstack = [torch.split(feature, native_counts, dim=0) for feature in deepstack_features]
    return torch.stack(
        [
            torch.stack(
                [split_deepstack[tap][view] for tap in range(3)]
                + [final_features[view]],
                dim=0,
            )
            for view in range(len(final_features))
        ],
        dim=0,
    )


def _text_mask(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    return attention_mask.bool() & input_ids.ne(int(model.config.image_token_id))


@torch.inference_mode()
def raw_qwen_signature(model, template: dict, device: torch.device):
    allowed = {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
    }
    inputs = {
        key: value.to(device)
        for key, value in template.items()
        if key in allowed and torch.is_tensor(value)
    }
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Use the normalized language-model output on both sides.  In
        # transformers 4.57, ``ForConditionalGeneration.hidden_states[-1]``
        # is the pre-final-norm layer hook whereas ``model.model(...)[0]`` is
        # the tensor consumed by lm_head.  Comparing those two positions makes
        # an otherwise exact injection look spuriously different.
        output = model.model(
            **inputs,
            use_cache=False,
            return_dict=True,
        )
        logits = model.lm_head(output.last_hidden_state)
    text_mask = _text_mask(model, input_ids, attention_mask)
    return output.last_hidden_state[text_mask].float(), logits[:, -1].float()


@torch.inference_mode()
def injected_qwen_signature(
    model,
    template: dict,
    feature_bundle: torch.Tensor,
    device: torch.device,
):
    """Inject [views,4,108,2560] final and DeepStack features."""
    if feature_bundle.ndim != 4 or feature_bundle.shape[1] != 4:
        raise ValueError(
            f"Expected feature bundle [views,4,tokens,dim], got {tuple(feature_bundle.shape)}"
        )
    input_ids = template["input_ids"].to(device)
    attention_mask = template["attention_mask"].to(device)
    image_grid_thw = template["image_grid_thw"].to(device)
    inputs_embeds = model.get_input_embeddings()(input_ids)
    final_features = feature_bundle[:, -1].reshape(-1, feature_bundle.shape[-1]).to(
        device=device,
        dtype=inputs_embeds.dtype,
    )
    image_mask, _ = model.model.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=final_features,
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, final_features)
    visual_pos_masks = image_mask[..., 0]
    deepstack_visual_embeds = [
        feature_bundle[:, tap_index]
        .reshape(-1, feature_bundle.shape[-1])
        .to(device=device, dtype=inputs_embeds.dtype)
        for tap_index in range(3)
    ]
    position_ids, _ = model.model.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        attention_mask=attention_mask,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            use_cache=False,
            return_dict=True,
        )
        logits = model.lm_head(output.last_hidden_state)
    text_mask = _text_mask(model, input_ids, attention_mask)
    return output.last_hidden_state[text_mask].float(), logits[:, -1].float()
