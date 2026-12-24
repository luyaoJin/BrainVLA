"""Paired fixed38 run with weak pooled multi-positive instruction alignment."""
import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'src/openvla_oft')]
sys.dont_write_bytecode = True
from repro_paths import bundle_output
from neural import train_spike_neural_encoder as base
from neural.fixed_neural_prompt import FixedNeuralPrompt

SLOTS = 38
POOL_WEIGHT = 0.01
DATA = str(ROOT/'data/train_neural_rlds_dataset')
_iter = base.iter_examples
_context = base.build_openvla_action_training_context
_save = base.save_spike_neural_bridge_checkpoint
_write_metrics = base.write_metrics
_vocab = base.collect_unit_vocab
_language_cache = base.build_language_embedding_cache
_compute_losses = base.compute_losses
STATE = {}


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str) + '\n')


def examples(dataset_dir, split):
    key = str(dataset_dir)
    if key not in STATE['paths']:
        raise RuntimeError(f'Training access outside the declared train/validation split: {key}')
    sessions = set(STATE['paths'][key])
    for x in _iter(DATA, split):
        if base.session_name_from_metadata(x.get('episode_metadata', {})) in sessions:
            yield x


def vocabulary(dataset_dirs, split, session_filter=None):
    return _vocab([STATE['train_path']], split, session_filter)


def language_cache(instructions, checkpoint_dir):
    cache = _language_cache(instructions, checkpoint_dir)
    assert cache.max_length <= SLOTS, cache.max_length
    # Cache width normally depends on the longest instruction in the selected
    # subset. Pad it explicitly so smoke, train, and validation all use 38 slots.
    if cache.max_length < SLOTS:
        for key in cache.embeddings:
            pad = SLOTS - cache.embeddings[key].shape[0]
            cache.embeddings[key] = torch.nn.functional.pad(cache.embeddings[key], (0, 0, 0, pad))
            cache.masks[key] = torch.nn.functional.pad(cache.masks[key], (0, pad), value=False)
            cache.instruction_masks[key] = torch.nn.functional.pad(
                cache.instruction_masks[key], (0, pad), value=False)
        cache.max_length = SLOTS
    assert cache.embedding_dim == 4096
    assert all(mask.numel() == SLOTS for mask in cache.instruction_masks.values())
    counts = {key: int(mask.sum()) for key, mask in cache.instruction_masks.items()}
    assert counts and min(counts.values()) > 0
    write(Path(STATE['out_dir'])/'language_target_spec.json', {
        'target': 'OpenVLA frozen task-instruction token embeddings',
        'target_shape': [SLOTS, cache.embedding_dim],
        'language_instruction_token_counts': counts,
        'neural_pool_token_count': SLOTS,
        'instruction_mask_used_for_neural_pool': False,
        'instruction_mask_used_for_policy_input': False,
    })
    return cache


class FixedLoss(base.FrozenOpenVLAActionLoss):
    def _splice_neural_language_embeddings(self, inputs, action_mask, neural, mask):
        inputs = self.fixed_prompt.splice(inputs, neural)
        language = inputs[~action_mask].reshape(inputs.shape[0], -1, inputs.shape[-1])
        return inputs, language

    def forward(self, neural_embeddings, neural_mask, openvla_batch, replace_mask=None,
                return_predictions=False, instructions=None):
        fixed = self.fixed_prompt.action_batch(
            openvla_batch, self.vla._process_action_masks(openvla_batch['labels']))
        assert neural_embeddings.shape[1:] == (SLOTS, 4096)
        assert neural_mask.all()
        result = super().forward(neural_embeddings, neural_mask, fixed,
                                 return_predictions=return_predictions, instructions=instructions)
        if not getattr(self, '_shape_checked', False):
            write(Path(STATE['out_dir'])/'fixed_prompt_spec.json', {
                'neural_shape': list(neural_embeddings.shape),
                'fixed_prompt_ids': self.fixed_prompt.ids,
                'prompt_tokens': len(self.fixed_prompt.ids),
                'policy_text_action_stop_shape': list(fixed['input_ids'].shape),
                'task_instruction_used_for_policy_inputs': False,
                'instruction_dependent_action_loss_weighting_retained': True,
            })
            self._shape_checked = True
        return result


def context(args, device, action_dim):
    for name in ('action_head', 'proprio_projector'):
        assert list(Path(args.pretrained_checkpoint).glob(name+'--*.pt'))
    ctx = _context(args, device, action_dim)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_checkpoint, trust_remote_code=False)
    ctx.loss_model.__class__ = FixedLoss
    ctx.loss_model.fixed_prompt = FixedNeuralPrompt.from_tokenizer(tokenizer, SLOTS)
    assert not any(p.requires_grad for p in ctx.loss_model.parameters())
    ctx.train_builder._prompt_instruction = lambda _: 'execute'
    ctx.val_builder._prompt_instruction = lambda _: 'execute'
    return ctx


def compute_losses(
    model, action_probe, batch: Mapping[str, Any], device,
    contrastive_weight, retrieval_ce_weight, retrieval_ce_label_smoothing,
    retrieval_ce_logit_scale, alignment_gap_weight, alignment_gap_margin,
    retrieval_target_pool, pooled_cosine_weight, pooled_mp_contrastive_weight,
    pooled_mp_contrastive_logit_scale, token_cosine_weight, token_mse_weight,
    token_norm_weight, action_weight, action_mean, action_std, action_weights,
    openvla_action_loss_model=None, openvla_action_weight=0.0,
):
    assert pooled_mp_contrastive_weight == POOL_WEIGHT
    assert not any(float(x) for x in (contrastive_weight, retrieval_ce_weight,
        alignment_gap_weight, pooled_cosine_weight, token_cosine_weight,
        token_mse_weight, token_norm_weight, action_weight))

    # Policy replacement always uses all 38 tokens, independently of language length.
    policy_batch = dict(batch)
    all_slots = torch.ones_like(batch['target_mask'], dtype=torch.bool)
    policy_batch['target_mask'] = all_slots
    policy_batch['replace_mask'] = all_slots
    pred, metrics, openvla_pred, openvla_target = _compute_losses(
        model, action_probe, policy_batch, device,
        0.0, 0.0, retrieval_ce_label_smoothing, retrieval_ce_logit_scale,
        0.0, alignment_gap_margin, retrieval_target_pool,
        0.0, 0.0, pooled_mp_contrastive_logit_scale,
        0.0, 0.0, 0.0, 0.0, action_mean, action_std, action_weights,
        openvla_action_loss_model, openvla_action_weight,
    )

    target = batch['target_embeddings'].to(device, non_blocking=True)
    language_mask = batch['target_mask'].to(device, non_blocking=True).bool()
    instruction_id = batch['instruction_id'].to(device, non_blocking=True).long()
    assert pred.shape[1:] == (SLOTS, 4096) and target.shape[1:] == (SLOTS, 4096)
    neural_mask = torch.ones(pred.shape[:2], dtype=torch.bool, device=pred.device)
    neural_pool = base.masked_mean(pred, neural_mask)
    language_pool = base.masked_mean(target, language_mask)
    neural_pool, language_pool = model.project_pooled_for_alignment(neural_pool, language_pool)
    if pooled_mp_contrastive_logit_scale > 0.0:
        scale = neural_pool.new_tensor(float(pooled_mp_contrastive_logit_scale))
    else:
        scale = model.logit_scale.exp()
    pooled_loss, pooled_metrics = base.symmetric_multi_positive_pooled_contrastive_loss(
        neural_pool, language_pool, instruction_id, scale)
    weighted = POOL_WEIGHT * pooled_loss

    if torch.is_grad_enabled() and pred.requires_grad and not STATE.get('gradient_ratio_written'):
        action_grad = torch.autograd.grad(metrics['openvla_action_loss'], pred, retain_graph=True)[0].float()
        pooled_grad = torch.autograd.grad(pooled_loss, pred, retain_graph=True)[0].float()
        ag = float(action_grad.norm())
        pg = float(pooled_grad.norm())
        action_slots = action_grad.norm(dim=-1).mean(0)
        pooled_slots = pooled_grad.norm(dim=-1).mean(0)
        assert torch.isfinite(action_slots).all() and (action_slots > 0).all(), action_slots
        assert torch.isfinite(pooled_slots).all() and (pooled_slots > 0).all(), pooled_slots
        assert openvla_action_loss_model is not None
        assert not any(p.requires_grad or p.grad is not None for p in openvla_action_loss_model.parameters())
        write(Path(STATE['out_dir'])/'objective_gradient_ratio.json', {
            'with_respect_to': 'neural_bridge_output_Bx38x4096',
            'action_gradient_norm': ag,
            'unweighted_pooled_gradient_norm': pg,
            'pooled_weight': POOL_WEIGHT,
            'weighted_pooled_gradient_norm': POOL_WEIGHT * pg,
            'weighted_pooled_to_action_gradient_ratio': POOL_WEIGHT * pg / max(ag, 1e-12),
            'action_slot_gradient_norms': action_slots.detach().cpu().tolist(),
            'unweighted_pooled_slot_gradient_norms': pooled_slots.detach().cpu().tolist(),
            'all_38_slots_receive_action_gradients': True,
            'all_38_slots_receive_pooled_gradients': True,
            'policy_components_frozen': True,
        })
        STATE['gradient_ratio_written'] = True

    metrics['loss'] = metrics['loss'] + weighted
    metrics.update(pooled_metrics)
    metrics['pooled_mp_weight'] = pred.new_tensor(POOL_WEIGHT)
    metrics['pooled_mp_weighted_loss'] = weighted
    metrics['pooled_neural_tokens'] = pred.new_tensor(float(SLOTS))
    metrics['pooled_language_tokens'] = language_mask.float().sum(1).mean()
    return pred, metrics, openvla_pred, openvla_target


def save(path, model, metadata=None, **kwargs):
    metadata = dict(metadata or {})
    metadata.update(
        fixed_neural_slots=True, fixed_neural_slot_count=SLOTS,
        instruction_mask_used_for_policy=False,
        neural_pool_uses_all_fixed_slots=True,
        language_pool_uses_instruction_mask=True,
        pooled_mp_contrastive_weight=POOL_WEIGHT,
        paired_control='no_language_alignment_fixed38_trainval_seed7',
        split_manifest=str(ROOT/'configs/split_manifest.json'), epoch=STATE.get('epoch'),
        checkpoint_selection_dataset='training_session_holdout',
    )
    _save(path, model, metadata=metadata, **kwargs)


def metrics(path, payload):
    STATE['epoch'] = payload['epoch']
    for partition in ('train', 'val'):
        x = payload[partition]
        expected = x['openvla_action_loss'] + POOL_WEIGHT * x['pooled_mp_contrastive_loss']
        assert np.isfinite(x['loss']) and abs(x['loss'] - expected) < 2e-5
        assert x['pooled_neural_tokens'] == SLOTS
    _write_metrics(path, payload)


def main():
    global DATA
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=ROOT/'outputs/training')
    parser.add_argument('--policy-checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    opts = parser.parse_args()
    DATA = str(opts.data_dir.expanduser().resolve())
    cfg = json.loads((ROOT/'configs/training.json').read_text())
    for key in ('pretrained_checkpoint', 'openvla_oft_root', 'closed_loop_val_script',
                'closed_loop_val_data_root_dir', 'closed_loop_val_neural_dataset_dir'):
        if cfg.get(key):
            cfg[key] = str(ROOT/cfg[key])
    cfg['closed_loop_val_python'] = sys.executable
    cfg['pretrained_checkpoint'] = str(opts.policy_checkpoint.expanduser().resolve())
    # D1 fine-tuning names the statistics after its paired RLDS dataset.
    stats = json.loads((Path(cfg['pretrained_checkpoint']) / 'dataset_statistics.json').read_text())
    if cfg['openvla_action_dataset_name'] not in stats and set(stats) == {'train_neural_rlds_dataset'}:
        cfg['openvla_action_dataset_name'] = 'train_neural_rlds_dataset'
    cfg['out_dir'] = str(bundle_output(opts.out_dir))
    # These are logical split labels. examples() reads DATA and filters sessions.
    cfg['train_dataset_dir'] = 'train_sessions'
    cfg['val_dataset_dir'] = 'validation_sessions'
    manifest = json.loads((ROOT/'configs/split_manifest.json').read_text())
    STATE.update(train_path=cfg['train_dataset_dir'], out_dir=cfg['out_dir'], paths={
        cfg['train_dataset_dir']: manifest['train_sessions'],
        cfg['val_dataset_dir']: manifest['validation_sessions']})
    if opts.smoke:
        cfg.update(epochs=1, batch_size=4,
                   max_train_examples=8, max_val_examples=8, max_train_steps=2,
                   wandb_mode='disabled')
        STATE['out_dir'] = cfg['out_dir']
    if Path(cfg['out_dir']).exists() and any(Path(cfg['out_dir']).iterdir()):
        raise FileExistsError(f"Refusing to append to an existing training run: {cfg['out_dir']}")
    assert not cfg['openvla_lora_enable']
    assert not cfg['openvla_action_train_action_head']
    assert not cfg['openvla_action_train_proprio_projector']
    assert cfg['num_latents'] == SLOTS and cfg['pooled_alignment_dim'] == 0
    assert cfg['pooled_mp_contrastive_weight'] == POOL_WEIGHT
    assert cfg['language_alignment_target'] == 'instruction'
    assert cfg['best_metric'] == 'openvla_action_val_r2_per_dim'
    assert not cfg['closed_loop_val'] and not cfg['within_session_split']
    assert cfg['causal_window_mode'] == 'lookback' and cfg['causal_action_windows']
    argv = []
    for k, v in cfg.items():
        if v is None:
            continue
        if isinstance(v, bool):
            argv.append(('--' if v else '--no-') + k)
        else:
            argv.extend(['--'+k, str(v)])
    sys.argv = [__file__, *argv]
    parsed = base.parse_args()
    write(Path(cfg['out_dir'])/'resolved_training_args.json', vars(parsed))
    random.seed(7)
    base.iter_examples = examples
    base.collect_unit_vocab = vocabulary
    base.build_language_embedding_cache = language_cache
    base.build_openvla_action_training_context = context
    base.compute_losses = compute_losses
    base.save_spike_neural_bridge_checkpoint = save
    base.write_metrics = metrics
    base.main()


if __name__ == '__main__':
    main()
