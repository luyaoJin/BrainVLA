"""neural policy adapter."""
from types import SimpleNamespace
import numpy as np
import torch
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

from neural import train_spike_neural_encoder as base
from neural.fixed_neural_prompt import FixedNeuralPrompt
from experiments.robot.openvla_utils import (
    get_action_head, get_processor, get_proprio_projector,
    prepare_images_for_vla, prepare_proprio_for_vla,
)
from experiments.robot.robot_utils import get_model

_normalize = base.normalize_spikes


def safe_load(path, map_location='cpu'):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    assert payload['metadata']['fixed_neural_slots']
    assert not payload.get('openvla_lora_state_dict'), 'Expected the frozen-policy neural encoder'
    model = base.SpikeNeuralLanguageBridge(base.SpikeNeuralEncoderConfig(**payload['config']))
    model.load_state_dict(payload['model_state_dict'], strict=True)
    return model, payload


def normalize(*args, **kwargs):
    # Preserve episode spikes until the existing per-query causal filter.
    args = list(args)
    if len(args) > 6:
        args[6] = 10**9
    else:
        kwargs['max_spikes'] = 10**9
    return _normalize(*args, **kwargs)


@torch.inference_mode()
def predict(bundle, image, pose, instruction, row_index=None):
    assert row_index is not None
    provider = bundle['neural_provider']
    assert provider.causal_action_windows and provider.causal_window_mode == 'lookback'
    neural = provider.get(row_index, '')
    assert neural.shape == (38, 4096)
    model, cfg, processor = bundle['model'], bundle['cfg'], bundle['processor']
    prompt = FixedNeuralPrompt.from_tokenizer(processor.tokenizer, 38)
    device = next(model.parameters()).device
    prepared = prepare_images_for_vla([np.asarray(image, dtype=np.uint8)], cfg)[0]
    inputs = processor('In: What action should the robot take to execute?\nOut:', prepared)
    inputs = inputs.to(device, dtype=torch.bfloat16)
    inputs['input_ids'] = prompt.prompt_tensor(1, device)
    inputs['attention_mask'] = torch.ones_like(inputs['input_ids'], dtype=torch.bool)
    replacement, mask = prompt.inference_replacement(neural.to(device))
    assert mask.sum().item() == 38
    proprio = prepare_proprio_for_vla(pose, model.norm_stats[cfg.unnorm_key]['proprio'], cfg.input_preprocessing)
    action, _ = model.predict_action(
        **inputs, unnorm_key=cfg.unnorm_key, proprio=proprio,
        proprio_projector=bundle['proprio_projector'], action_head=bundle['action_head'],
        use_film=False, neural_language_embeddings=replacement, neural_language_mask=mask,
        replace_language_embeddings=True, neural_language_blend_alpha=1.0, do_sample=False)
    return np.asarray(action, dtype=np.float64)


def build_model_bundle(args):
    # The model and both heads are loaded by the existing read-only policy loader.
    cfg = SimpleNamespace(
        model_family="openvla", pretrained_checkpoint=args.pretrained_checkpoint,
        center_crop=args.center_crop, input_preprocessing=args.input_preprocessing,
        num_images_in_input=1, use_proprio=True, use_l1_regression=True,
        use_diffusion=False, num_diffusion_steps_train=50,
        num_diffusion_steps_inference=50, use_film=False, lora_rank=32,
        load_in_8bit=False, load_in_4bit=False, unnorm_key=args.unnorm_key,
        neural_replace_language_embeddings=True, neural_language_blend_alpha=1.0,
    )
    model = get_model(cfg)
    if cfg.unnorm_key == "auto":
        if len(model.norm_stats) != 1:
            raise ValueError(f"Specify --unnorm-key from {list(model.norm_stats)}")
        cfg.unnorm_key = next(iter(model.norm_stats))
    if cfg.unnorm_key not in model.norm_stats:
        raise KeyError(f"Unknown normalization key {cfg.unnorm_key!r}: {list(model.norm_stats)}")
    processor = get_processor(cfg)
    action_head = get_action_head(cfg, model.llm_dim)
    proprio_projector = get_proprio_projector(cfg, model.llm_dim, proprio_dim=7)
    for module in (model, action_head, proprio_projector):
        module.requires_grad_(False)
        module.eval()

    # Preserve the fixed-slot and per-query causal filtering used by the recorded run.
    base.load_spike_neural_bridge_checkpoint = safe_load
    base.normalize_spikes = normalize
    base.SpikeNeuralEmbeddingProvider._length_for_instruction = lambda self, _: 38
    base.SpikeNeuralEmbeddingProvider.get_language_mask = lambda self, _: None
    provider = base.SpikeNeuralEmbeddingProvider(
        bridge_checkpoint=args.neural_language_checkpoint,
        neural_dataset_dir=args.neural_data_path,
        language_checkpoint=args.pretrained_checkpoint,
        device=args.neural_device,
        cache_embeddings=True,
    )
    return dict(cfg=cfg, model=model, processor=processor, action_head=action_head,
                proprio_projector=proprio_projector, neural_provider=provider)
