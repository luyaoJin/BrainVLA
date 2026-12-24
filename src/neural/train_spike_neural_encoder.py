#!/usr/bin/env python3
"""Train a sparse spike-token neural encoder against OpenVLA language embeddings."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from repro_paths import ROOT as BUNDLE_ROOT
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if os.getenv("ENABLE_DEBUGPY") == "1":
    import debugpy
    # Connect to the debug server
    debugpy.listen(('localhost', 9417))
    print("Waiting for debugger attach...")
    debugpy.wait_for_client()
    print("Debugger attached")

from neural.neural_language_bridge import (
    DEFAULT_ACTION_COLUMNS,
    build_language_embedding_cache,
    instruction_span_mask_for_instruction,
    token_ids_for_instruction,
    masked_cosine_loss,
    masked_mean,
    masked_mse_loss,
    masked_norm_loss,
    multi_positive_contrastive_loss,
)
from torch_brain.nn import (
    Embedding as TBrainEmbedding,
    FeedForward as TBrainFeedForward,
    InfiniteVocabEmbedding,
    RotaryCrossAttention,
    RotarySelfAttention,
    RotaryTimeEmbedding,
)


DEFAULT_CHECKPOINT = str(BUNDLE_ROOT / "checkpoints/policy")


IGNORE_INDEX = -100
DEFAULT_NEURAL_INTENTION_TEXT = "execute the motor intention decoded from the above neural activity"


def multi_positive_cross_entropy_from_logits(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    log_prob = torch.nn.functional.log_softmax(logits.float(), dim=dim)
    positives = positive_mask.to(dtype=log_prob.dtype)
    denom = positives.sum(dim=dim).clamp_min(1.0)
    return -((log_prob * positives).sum(dim=dim) / denom).mean()


def symmetric_multi_positive_pooled_contrastive_loss(
    pred_pool: torch.Tensor,
    target_pool: torch.Tensor,
    instruction_id: torch.Tensor,
    logit_scale: torch.Tensor,
    max_scale: float = 100.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    similarity = pred_pool.float() @ target_pool.float().t()
    scale = logit_scale.float().clamp(max=float(max_scale))
    logits = similarity * scale
    positive_mask = instruction_id.view(-1, 1).eq(instruction_id.view(1, -1))
    loss_p2t = multi_positive_cross_entropy_from_logits(logits, positive_mask, dim=1)
    loss_t2p = multi_positive_cross_entropy_from_logits(logits.t(), positive_mask.t(), dim=1)
    loss = 0.5 * (loss_p2t + loss_t2p)

    negative_mask = ~positive_mask
    positive_count = positive_mask.sum(dim=1).to(similarity.dtype)
    positive_similarity = similarity.masked_fill(~positive_mask, 0.0).sum(dim=1) / positive_count.clamp_min(1.0)
    if negative_mask.any():
        negative_count = negative_mask.sum(dim=1).to(similarity.dtype).clamp_min(1.0)
        negative_similarity_mean = similarity.masked_fill(~negative_mask, 0.0).sum(dim=1) / negative_count
        negative_similarity_hard = similarity.masked_fill(~negative_mask, torch.finfo(similarity.dtype).min).max(dim=1).values
    else:
        negative_similarity_mean = torch.zeros_like(positive_similarity)
        negative_similarity_hard = torch.zeros_like(positive_similarity)

    metrics = {
        "pooled_mp_contrastive_loss": loss,
        "pooled_mp_loss_p2t": loss_p2t,
        "pooled_mp_loss_t2p": loss_t2p,
        "pooled_mp_logit_scale": scale.detach(),
        "pooled_mp_pos_sim": positive_similarity.mean(),
        "pooled_mp_neg_sim_mean": negative_similarity_mean.mean(),
        "pooled_mp_neg_sim_hard": negative_similarity_hard.mean(),
        "pooled_mp_gap_mean": (positive_similarity - negative_similarity_mean).mean(),
        "pooled_mp_gap_hard": (positive_similarity - negative_similarity_hard).mean(),
        "pooled_mp_positive_count": positive_count.mean(),
        "pooled_mp_duplicate_positive_count": (positive_count - 1.0).clamp_min(0.0).mean(),
        "pooled_mp_batch_unique_instruction_ratio": similarity.new_tensor(
            instruction_id.unique().numel() / max(instruction_id.numel(), 1)
        ),
        "pooled_mp_self_diag_sim": similarity.diagonal().mean(),
    }
    return loss, metrics


INPUT_TOKEN_TYPE_SPIKE = 0
INPUT_TOKEN_TYPE_START = 1
INPUT_TOKEN_TYPE_END = 2
INPUT_TOKEN_TYPE_COUNT = 4
CAUSAL_WINDOW_MODES = ("lookback", "prefix", "same_bin", "chunk_prefix")
DEFAULT_ACTION_BIN_SECONDS = 0.02


@dataclass
class SpikeNeuralEncoderConfig:
    unit_vocab_size: int
    max_spikes: int = 4096
    sequence_length: float = 1.0
    timestamp_min: float = 0.0
    model_dim: int = 256
    llm_dim: int = 4096
    num_latents: int = 32
    num_encoder_latents: int = 0
    num_heads: int = 8
    depth: int = 4
    dropout: float = 0.1
    dim_head: int = 64
    cross_heads: int = 1
    llm_projector_hidden_dim: int = 0
    pooled_alignment_dim: int = 0
    emb_init_scale: float = 0.02
    t_min: float = 1e-4
    t_max: float = 4.0


@dataclass
class SpikeEpisode:
    unit_tokens: np.ndarray
    timestamps: np.ndarray
    instruction: str
    source: str
    token_types: Optional[np.ndarray] = None
    unit_vocab_tokens: Optional[np.ndarray] = None
    target_action: Optional[np.ndarray] = None
    input_mask: Optional[np.ndarray] = None
    step_actions: Optional[np.ndarray] = None
    step_action_times: Optional[np.ndarray] = None
    step_images: Optional[np.ndarray] = None
    step_proprio: Optional[np.ndarray] = None
    openvla_image: Optional[np.ndarray] = None
    openvla_proprio: Optional[np.ndarray] = None
    openvla_actions: Optional[np.ndarray] = None
    action_time: float = -1.0
    window_start: float = -1.0
    window_end: float = -1.0
    step_index: int = -1
    session_file: str = ""
    session_path: str = ""
    session_epoch_index: int = -1
    episode_index: int = -1
    pair_index: int = -1
    sample_stem: str = ""
    primary_task_tag: str = ""
    row_start: int = -1
    row_stop: int = -1


class SpikeTokenLatentEncoder(nn.Module):
    """POYO-style encoder: spike tokens -> cross-attention latents -> self-attention latents."""

    def __init__(
        self,
        config: SpikeNeuralEncoderConfig,
        unit_vocab: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        if config.model_dim % config.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")

        self.config = config
        self.unit_emb = InfiniteVocabEmbedding(config.model_dim, init_scale=config.emb_init_scale)
        if unit_vocab is not None:
            self.initialize_unit_vocab(unit_vocab)
        self.token_type_emb = TBrainEmbedding(4, config.model_dim, init_scale=config.emb_init_scale)
        encoder_latents = int(config.num_encoder_latents) if int(config.num_encoder_latents) > 0 else int(config.num_latents)
        self.num_encoder_latents = encoder_latents
        self.use_output_queries = encoder_latents != int(config.num_latents)

        self.latent_emb = TBrainEmbedding(
            encoder_latents,
            config.model_dim,
            init_scale=config.emb_init_scale,
        )
        if self.use_output_queries:
            self.output_query_emb = TBrainEmbedding(
                config.num_latents,
                config.model_dim,
                init_scale=config.emb_init_scale,
            )
            self.output_atn = RotaryCrossAttention(
                dim=config.model_dim,
                heads=config.cross_heads,
                dropout=config.dropout,
                dim_head=config.dim_head,
                rotate_value=True,
            )
            self.output_ffn = nn.Sequential(
                nn.LayerNorm(config.model_dim),
                TBrainFeedForward(dim=config.model_dim, dropout=config.dropout),
            )
        else:
            self.output_query_emb = None
            self.output_atn = None
            self.output_ffn = None
        self.rotary_emb = RotaryTimeEmbedding(
            config.dim_head,
            config.dim_head // 2,
            config.t_min,
            config.t_max,
        )

        latent_timestamps = torch.linspace(
            float(config.timestamp_min),
            float(config.sequence_length),
            encoder_latents,
        )
        self.register_buffer("latent_timestamps", latent_timestamps, persistent=False)
        output_timestamps = torch.linspace(
            float(config.timestamp_min),
            float(config.sequence_length),
            config.num_latents,
        )
        self.register_buffer("output_timestamps", output_timestamps, persistent=False)

        self.dropout = nn.Dropout(config.dropout)
        self.enc_atn = RotaryCrossAttention(
            dim=config.model_dim,
            heads=config.cross_heads,
            dropout=config.dropout,
            dim_head=config.dim_head,
            rotate_value=True,
        )
        self.enc_ffn = nn.Sequential(
            nn.LayerNorm(config.model_dim),
            TBrainFeedForward(dim=config.model_dim, dropout=config.dropout),
        )

        self.proc_layers = nn.ModuleList([])
        for _ in range(config.depth):
            self.proc_layers.append(
                nn.Sequential(
                    RotarySelfAttention(
                        dim=config.model_dim,
                        heads=config.num_heads,
                        dropout=config.dropout,
                        dim_head=config.dim_head,
                        rotate_value=True,
                    ),
                    nn.Sequential(
                        nn.LayerNorm(config.model_dim),
                        TBrainFeedForward(dim=config.model_dim, dropout=config.dropout),
                    ),
                )
            )

        if int(config.llm_projector_hidden_dim) > 0:
            self.to_llm = nn.Sequential(
                nn.LayerNorm(config.model_dim),
                nn.Linear(config.model_dim, int(config.llm_projector_hidden_dim)),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(int(config.llm_projector_hidden_dim), config.llm_dim),
            )
        else:
            self.to_llm = nn.Sequential(
                nn.LayerNorm(config.model_dim),
                nn.Linear(config.model_dim, config.llm_dim),
            )

    def initialize_unit_vocab(self, unit_vocab: Sequence[str]) -> None:
        vocab = list(unit_vocab)
        if "NA" in vocab:
            raise ValueError("'NA' is reserved by InfiniteVocabEmbedding for padding")
        if self.unit_emb.is_lazy():
            self.unit_emb.initialize_vocab(vocab)
            self.config.unit_vocab_size = len(self.unit_emb.vocab)
            return

        existing_vocab = list(self.unit_emb.vocab.keys())[1:]
        if existing_vocab != vocab:
            raise ValueError("unit_vocab does not match the initialized unit embedding vocabulary")

    def num_unit_embeddings(self) -> int:
        if self.unit_emb.is_lazy():
            return int(self.config.unit_vocab_size)
        return len(self.unit_emb.vocab)

    def forward(
        self,
        input_unit_index: torch.Tensor,
        input_timestamps: torch.Tensor,
        input_mask: torch.Tensor,
        input_token_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_unit_index.shape != input_timestamps.shape:
            raise ValueError("input_unit_index and input_timestamps must have the same shape")
        if input_token_type is not None and input_unit_index.shape != input_token_type.shape:
            raise ValueError("input_unit_index and input_token_type must have the same shape")

        input_mask = input_mask.bool()
        input_unit_index = input_unit_index.long().clamp(0, self.num_unit_embeddings() - 1)
        input_timestamps = input_timestamps.float().clamp(
            min=float(self.config.timestamp_min),
            max=float(self.config.sequence_length),
        )
        if input_token_type is None:
            input_token_type = torch.zeros_like(input_unit_index, dtype=torch.long)
        else:
            input_token_type = input_token_type.to(device=input_unit_index.device)
        input_token_type = input_token_type.long().clamp(0, INPUT_TOKEN_TYPE_COUNT - 1)

        inputs = self.unit_emb(input_unit_index) + self.token_type_emb(input_token_type)
        inputs = inputs.masked_fill(~input_mask.unsqueeze(-1), 0.0)
        input_timestamp_emb = self.rotary_emb(input_timestamps)

        batch_size = input_unit_index.shape[0]
        latent_index = torch.arange(self.num_encoder_latents, device=input_unit_index.device)
        latent_index = latent_index.unsqueeze(0).expand(batch_size, -1)
        latents = self.latent_emb(latent_index)
        latent_timestamps = self.latent_timestamps.to(
            device=input_unit_index.device,
            dtype=input_timestamps.dtype,
        )
        latent_timestamps = latent_timestamps.unsqueeze(0).expand(batch_size, -1)
        latent_timestamp_emb = self.rotary_emb(latent_timestamps)

        latents = latents + self.enc_atn(
            latents,
            inputs,
            latent_timestamp_emb,
            input_timestamp_emb,
            input_mask,
        )
        latents = latents + self.enc_ffn(latents)

        for self_attn, self_ff in self.proc_layers:
            latents = latents + self.dropout(self_attn(latents, latent_timestamp_emb))
            latents = latents + self.dropout(self_ff(latents))

        if self.use_output_queries:
            output_index = torch.arange(self.config.num_latents, device=input_unit_index.device)
            output_index = output_index.unsqueeze(0).expand(batch_size, -1)
            outputs = self.output_query_emb(output_index)
            output_timestamps = self.output_timestamps.to(
                device=input_unit_index.device,
                dtype=input_timestamps.dtype,
            )
            output_timestamps = output_timestamps.unsqueeze(0).expand(batch_size, -1)
            output_timestamp_emb = self.rotary_emb(output_timestamps)
            memory_mask = torch.ones(
                batch_size,
                self.num_encoder_latents,
                dtype=torch.bool,
                device=input_unit_index.device,
            )
            outputs = outputs + self.output_atn(
                outputs,
                latents,
                output_timestamp_emb,
                latent_timestamp_emb,
                memory_mask,
            )
            outputs = outputs + self.output_ffn(outputs)
            latents = outputs

        return self.to_llm(latents)


class SpikeNeuralLanguageBridge(nn.Module):
    """Maps sparse spike unit/timestamp tokens into OpenVLA language embedding space."""

    def __init__(
        self,
        config: SpikeNeuralEncoderConfig,
        unit_vocab: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = SpikeTokenLatentEncoder(config, unit_vocab=unit_vocab)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))
        if int(config.pooled_alignment_dim) > 0:
            self.neural_pool_projector = nn.Linear(config.llm_dim, int(config.pooled_alignment_dim))
            self.text_pool_projector = nn.Linear(config.llm_dim, int(config.pooled_alignment_dim))
        else:
            self.neural_pool_projector = None
            self.text_pool_projector = None

    def forward(
        self,
        input_unit_index: torch.Tensor,
        input_timestamps: torch.Tensor,
        input_mask: torch.Tensor,
        input_token_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encoder(input_unit_index, input_timestamps, input_mask, input_token_type)

    def uses_pooled_alignment_projection(self) -> bool:
        return self.neural_pool_projector is not None and self.text_pool_projector is not None

    def project_pooled_for_alignment(
        self,
        pred_pool: torch.Tensor,
        target_pool: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.uses_pooled_alignment_projection():
            pred_pool = self.neural_pool_projector(pred_pool.float())
            target_pool = self.text_pool_projector(target_pool.float())
        return (
            torch.nn.functional.normalize(pred_pool.float(), dim=-1),
            torch.nn.functional.normalize(target_pool.float(), dim=-1),
        )


class EmbeddingActionProbe(nn.Module):
    """Training-only probe that encourages spike embeddings to preserve action state."""

    def __init__(self, llm_dim: int, action_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(masked_mean(embeddings, mask))


class OpenVLAActionBatchBuilder:
    """Builds OpenVLA action-training samples from a loaded neural episode."""

    def __init__(
        self,
        batch_transform: Any,
        dataset_name: str,
        use_proprio: bool,
        prompt_mode: str = "original",
        neural_prompt_text: str = DEFAULT_NEURAL_INTENTION_TEXT,
        language_dropout_prob: float = 0.0,
        input_preprocessing: str = "policy",
        proprio_norm_stats: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.batch_transform = batch_transform
        self.dataset_name = str(dataset_name)
        self.use_proprio = bool(use_proprio)
        if input_preprocessing not in {"policy", "legacy_raw"}:
            raise ValueError(f"Unknown input preprocessing mode: {input_preprocessing}")
        if input_preprocessing == "policy" and use_proprio and proprio_norm_stats is None:
            raise ValueError("Policy preprocessing requires proprio normalization statistics")
        self.input_preprocessing = input_preprocessing
        self.proprio_norm_stats = proprio_norm_stats
        if prompt_mode not in {"original", "neural_only", "neural_with_language", "neural_language_dropout"}:
            raise ValueError(f"Unsupported OpenVLA action prompt mode: {prompt_mode}")
        self.prompt_mode = str(prompt_mode)
        self.neural_prompt_text = str(neural_prompt_text or DEFAULT_NEURAL_INTENTION_TEXT).strip()
        self.language_dropout_prob = min(max(float(language_dropout_prob), 0.0), 1.0)

    def _prompt_instruction(self, instruction: str) -> str:
        instruction = str(instruction).strip()
        if self.prompt_mode == "original":
            return instruction

        include_language = self.prompt_mode == "neural_with_language"
        if self.prompt_mode == "neural_language_dropout":
            include_language = random.random() >= self.language_dropout_prob

        base = self.neural_prompt_text.rstrip(" .?\n\t")
        if include_language and instruction:
            return f"{base} for task {instruction}"
        return base

    def __call__(self, episode: SpikeEpisode) -> Dict[str, Any]:
        if episode.openvla_image is None or episode.openvla_actions is None:
            raise ValueError(f"Episode {episode.source} does not have OpenVLA action fields")

        from experiments.robot.openvla_utils import prepare_images_for_vla, prepare_proprio_for_vla

        image_cfg = SimpleNamespace(input_preprocessing=self.input_preprocessing, center_crop=True)
        image = prepare_images_for_vla([np.asarray(episode.openvla_image)], image_cfg)[0]
        observation: Dict[str, Any] = {
            "image_primary": np.expand_dims(np.asarray(image), axis=0),
        }
        if self.use_proprio:
            if episode.openvla_proprio is None:
                raise ValueError(f"Episode {episode.source} is missing proprio for OpenVLA action loss")
            observation["proprio"] = np.expand_dims(
                prepare_proprio_for_vla(
                    episode.openvla_proprio, self.proprio_norm_stats, self.input_preprocessing
                ),
                axis=0,
            )

        rlds_batch = {
            "dataset_name": self.dataset_name,
            "action": np.asarray(episode.openvla_actions, dtype=np.float32),
            "observation": observation,
            "task": {"language_instruction": self._prompt_instruction(episode.instruction).encode("utf-8")},
        }
        return self.batch_transform(rlds_batch)


class FrozenOpenVLAActionLoss(nn.Module):
    """Differentiable frozen-OpenVLA action loss for neural language embeddings.

    Dataset actions are stored in raw kinematics units. The action head emits
    q01/q99-normalized actions in [-1, 1], matching OFT finetune. L1/MSE/MAE
    compare normalized GT vs normalized predictions. When predictions are
    returned for R², they are unnormalized and compared to raw GT.
    """

    def __init__(
        self,
        vla: nn.Module,
        action_head: nn.Module,
        get_current_action_mask: Any,
        get_next_actions_mask: Any,
        proprio_projector: Optional[nn.Module] = None,
        use_proprio: bool = True,
        use_film: bool = False,
        replace_language_embeddings: bool = True,
        neural_blend_alpha: float = 1.0,
        loss_type: str = "l1",
        loss_std_floor: float = 1e-6,
        train_vla_lora: bool = False,
        openvla_lora_config: Optional[Mapping[str, Any]] = None,
        train_action_head: bool = False,
        train_proprio_projector: bool = False,
        conditioning_mode: str = "replace_language",
        neural_token_mask_mode: str = "target_mask",
        action_unnorm_key: str = "train_rlds_dataset",
        action_dim_weights: Optional[torch.Tensor] = None,
        finger_gate_weight: float = 0.0,
        release_finger_weight: float = 0.0,
        release_open_weight: float = 0.0,
        grasp_close_weight: float = 0.0,
        grasp_close_scope: str = "keyword",
        orient_roll_weight: float = 0.0,
        orient_finger_scale: float = 1.0,
        pinch_dim: int = 4,
        scoop_dim: int = 5,
        roll_dim: int = 3,
    ) -> None:
        super().__init__()
        self.vla = vla
        self.action_head = action_head
        self.proprio_projector = proprio_projector
        self.get_current_action_mask = get_current_action_mask
        self.get_next_actions_mask = get_next_actions_mask
        self.use_proprio = bool(use_proprio)
        self.use_film = bool(use_film)
        self.replace_language_embeddings = bool(replace_language_embeddings)
        self.neural_blend_alpha = float(neural_blend_alpha)
        if not 0.0 <= self.neural_blend_alpha <= 1.0:
            raise ValueError(f"neural_blend_alpha must be in [0, 1], got {self.neural_blend_alpha}")
        self.loss_type = str(loss_type)
        self.loss_std_floor = float(loss_std_floor)
        self.finger_gate_weight = float(finger_gate_weight)
        self.release_finger_weight = float(release_finger_weight)
        self.release_open_weight = float(release_open_weight)
        self.grasp_close_weight = float(grasp_close_weight)
        if grasp_close_scope not in {"keyword", "grasp_command"}:
            raise ValueError(f"Unsupported grasp_close_scope: {grasp_close_scope}")
        self.grasp_close_scope = str(grasp_close_scope)
        self.orient_roll_weight = float(orient_roll_weight)
        self.orient_finger_scale = float(orient_finger_scale)
        if self.orient_finger_scale <= 0:
            raise ValueError("orient_finger_scale must be positive")
        self.pinch_dim = int(pinch_dim)
        self.scoop_dim = int(scoop_dim)
        self.roll_dim = int(roll_dim)
        if action_dim_weights is None:
            self.register_buffer("action_dim_weights", torch.empty(0), persistent=False)
        else:
            weights = torch.as_tensor(action_dim_weights, dtype=torch.float32).reshape(-1)
            if torch.any(weights <= 0):
                raise ValueError("OpenVLA action dim weights must be positive")
            self.register_buffer("action_dim_weights", weights, persistent=False)
        self.train_vla_lora = bool(train_vla_lora)
        self.openvla_lora_config = dict(openvla_lora_config or {})
        self.train_action_head = bool(train_action_head)
        self.train_proprio_projector = bool(train_proprio_projector)
        if conditioning_mode not in {"replace_language", "prepend_neural"}:
            raise ValueError(f"Unsupported OpenVLA neural conditioning mode: {conditioning_mode}")
        if neural_token_mask_mode not in {"target_mask", "all_latents"}:
            raise ValueError(f"Unsupported OpenVLA neural token mask mode: {neural_token_mask_mode}")
        self.conditioning_mode = str(conditioning_mode)
        self.neural_token_mask_mode = str(neural_token_mask_mode)
        self.action_unnorm_key = str(action_unnorm_key)
        self.register_buffer("action_loss_mean", torch.empty(0), persistent=False)
        self.register_buffer("action_loss_std", torch.empty(0), persistent=False)
        self._register_action_norm_stats(self.action_unnorm_key)
        if self.train_vla_lora:
            self._freeze_except_lora(vla)
        else:
            self._freeze(vla)
        if self.train_action_head:
            self._unfreeze(action_head)
        else:
            self._freeze(action_head)
        if proprio_projector is not None:
            if self.train_proprio_projector:
                self._unfreeze(proprio_projector)
            else:
                self._freeze(proprio_projector)

    @staticmethod
    def _freeze(module: nn.Module) -> None:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _freeze_except_lora(module: nn.Module) -> None:
        module.eval()
        for name, parameter in module.named_parameters():
            parameter.requires_grad_("lora_" in name)

    @staticmethod
    def _unfreeze(module: nn.Module) -> None:
        module.train()
        for parameter in module.parameters():
            parameter.requires_grad_(True)

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(int(parameter.numel()) for parameter in self.trainable_parameters())

    def _register_action_norm_stats(self, unnorm_key: str) -> None:
        from prismatic.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE
        from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType

        stats = self.vla.get_action_stats(unnorm_key)
        if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
            low = np.asarray(stats["min"], dtype=np.float32)
            high = np.asarray(stats["max"], dtype=np.float32)
        elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
            low = np.asarray(stats["q01"], dtype=np.float32)
            high = np.asarray(stats["q99"], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported OpenVLA action normalization: {ACTION_PROPRIO_NORMALIZATION_TYPE}")
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
        unused = np.asarray(stats["min"], dtype=np.float32) == np.asarray(stats["max"], dtype=np.float32)
        self.action_norm_type = str(ACTION_PROPRIO_NORMALIZATION_TYPE)
        self.register_buffer("action_norm_low", torch.from_numpy(low), persistent=False)
        self.register_buffer("action_norm_high", torch.from_numpy(high), persistent=False)
        self.register_buffer("action_norm_mask", torch.from_numpy(mask), persistent=False)
        self.register_buffer("action_unused_mask", torch.from_numpy(unused), persistent=False)

    def _action_stat_like(self, actions: torch.Tensor, name: str) -> torch.Tensor:
        stat = getattr(self, name)
        return stat.to(device=actions.device, dtype=actions.dtype if stat.dtype.is_floating_point else torch.bool)

    def _normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        low = self._action_stat_like(actions, "action_norm_low")
        high = self._action_stat_like(actions, "action_norm_high")
        mask = self._action_stat_like(actions, "action_norm_mask")
        unused = self._action_stat_like(actions, "action_unused_mask")
        # Match OFT RLDS BOUNDS / BOUNDS_Q99: map [low, high] -> [-1, 1], unused dims to 0.
        scale = high - low + 1e-8
        normalized = (2.0 * (actions - low) / scale - 1.0).clamp(-1.0, 1.0)
        normalized = torch.where(mask, normalized, actions)
        return torch.where(unused, torch.zeros_like(normalized), normalized)

    def _unnormalize_actions(self, normalized_actions: torch.Tensor) -> torch.Tensor:
        low = self._action_stat_like(normalized_actions, "action_norm_low")
        high = self._action_stat_like(normalized_actions, "action_norm_high")
        mask = self._action_stat_like(normalized_actions, "action_norm_mask")
        raw = 0.5 * (normalized_actions + 1.0) * (high - low + 1e-8) + low
        return torch.where(mask, raw, normalized_actions)

    @staticmethod
    def _head(module: nn.Module) -> nn.Module:
        return module.module if hasattr(module, "module") else module

    @staticmethod
    def _module_device(module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def train(self, mode: bool = True) -> "FrozenOpenVLAActionLoss":  # type: ignore[override]
        super().train(False)
        self.vla.eval()
        if self.train_vla_lora:
            self.vla.language_model.train(bool(mode))
        if self.train_action_head:
            self.action_head.train(bool(mode))
        else:
            self.action_head.eval()
        if self.proprio_projector is not None:
            if self.train_proprio_projector:
                self.proprio_projector.train(bool(mode))
            else:
                self.proprio_projector.eval()
        return self

    def set_action_loss_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        device = self._module_device(self.vla)
        self.action_loss_mean = mean.detach().to(device=device, dtype=torch.float32)
        self.action_loss_std = std.detach().to(device=device, dtype=torch.float32)

    def _splice_neural_language_embeddings(
        self,
        input_embeddings: torch.Tensor,
        all_actions_mask: torch.Tensor,
        neural_embeddings: torch.Tensor,
        neural_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, hidden_dim = input_embeddings.shape
        language_embeddings = input_embeddings[~all_actions_mask].reshape(batch_size, -1, hidden_dim)
        replacement = language_embeddings.clone()
        replace_len = min(int(replacement.shape[1]), int(neural_embeddings.shape[1]))
        if replace_len <= 0:
            return input_embeddings, language_embeddings

        neural_slice = neural_embeddings[:, :replace_len].to(
            device=input_embeddings.device,
            dtype=input_embeddings.dtype,
        )
        mask_slice = neural_mask[:, :replace_len].to(device=input_embeddings.device).bool().unsqueeze(-1)
        text_slice = replacement[:, :replace_len]
        if self.neural_blend_alpha < 1.0:
            neural_slice = text_slice + self.neural_blend_alpha * (neural_slice - text_slice)
        replacement[:, :replace_len] = torch.where(mask_slice, neural_slice, text_slice)

        if self.replace_language_embeddings:
            input_embeddings = self.vla._replace_input_embeddings(
                input_embeddings,
                ~all_actions_mask,
                replacement,
            )
        return input_embeddings, replacement

    def _neural_prompt_mask(
        self,
        neural_embeddings: torch.Tensor,
        neural_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.neural_token_mask_mode == "all_latents":
            return torch.ones(
                neural_embeddings.shape[:2],
                dtype=torch.bool,
                device=neural_embeddings.device,
            )
        return neural_mask.to(device=neural_embeddings.device).bool()

    def _prepend_neural_prompt_embeddings(
        self,
        input_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        all_actions_mask: torch.Tensor,
        neural_embeddings: torch.Tensor,
        neural_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, hidden_dim = input_embeddings.shape
        neural_tokens = neural_embeddings.to(device=input_embeddings.device, dtype=input_embeddings.dtype)
        if neural_tokens.ndim != 3 or neural_tokens.shape[0] != batch_size or neural_tokens.shape[2] != hidden_dim:
            raise ValueError(
                "neural embeddings must have shape (B, T, D) matching OpenVLA embeddings; "
                f"got {tuple(neural_tokens.shape)} for input {tuple(input_embeddings.shape)}"
            )
        prompt_mask = self._neural_prompt_mask(neural_tokens, neural_mask)
        if prompt_mask.shape != neural_tokens.shape[:2]:
            raise ValueError(
                "neural prompt mask must match neural token shape; "
                f"got {tuple(prompt_mask.shape)} for tokens {tuple(neural_tokens.shape[:2])}"
            )
        neural_tokens = neural_tokens.masked_fill(~prompt_mask.unsqueeze(-1), 0.0)
        insert_zeros = torch.zeros(
            batch_size,
            neural_tokens.shape[1],
            dtype=all_actions_mask.dtype,
            device=all_actions_mask.device,
        )
        ignore_labels = torch.full(
            (batch_size, neural_tokens.shape[1]),
            fill_value=IGNORE_INDEX,
            dtype=labels.dtype,
            device=labels.device,
        )
        neural_attention = prompt_mask.to(dtype=attention_mask.dtype, device=attention_mask.device)

        input_embeddings = torch.cat(
            [input_embeddings[:, :1], neural_tokens, input_embeddings[:, 1:]],
            dim=1,
        )
        attention_mask = torch.cat(
            [attention_mask[:, :1], neural_attention, attention_mask[:, 1:]],
            dim=1,
        )
        labels = torch.cat([labels[:, :1], ignore_labels, labels[:, 1:]], dim=1)
        all_actions_mask = torch.cat(
            [all_actions_mask[:, :1], insert_zeros, all_actions_mask[:, 1:]],
            dim=1,
        )
        language_embeddings = input_embeddings[~all_actions_mask].reshape(batch_size, -1, hidden_dim)
        return input_embeddings, attention_mask, labels, all_actions_mask, language_embeddings, prompt_mask

    def _instruction_finger_gate(
        self,
        instructions: Optional[Sequence[str]],
        batch_size: int,
        action_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gate = torch.ones(batch_size, action_dim, device=device, dtype=dtype)
        extra = float(self.finger_gate_weight)
        if extra <= 1.0 or not instructions:
            return gate
        if len(instructions) != batch_size:
            raise ValueError(
                f"Expected {batch_size} instructions for finger gating, got {len(instructions)}"
            )
        pinch = int(self.pinch_dim)
        scoop = int(self.scoop_dim)
        for row, instruction in enumerate(instructions):
            text = str(instruction).lower()
            if "release" in text:
                if 0 <= pinch < action_dim:
                    gate[row, pinch] = extra
                if 0 <= scoop < action_dim:
                    gate[row, scoop] = extra
            elif "scoop" in text:
                if 0 <= scoop < action_dim:
                    gate[row, scoop] = extra
            elif "pinch" in text:
                if 0 <= pinch < action_dim:
                    gate[row, pinch] = extra
            elif "grasp" in text:
                if 0 <= pinch < action_dim:
                    gate[row, pinch] = extra
                if 0 <= scoop < action_dim:
                    gate[row, scoop] = extra
        return gate

    def _release_finger_gate(
        self,
        instructions: Optional[Sequence[str]],
        batch_size: int,
        action_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gate = torch.ones(batch_size, action_dim, device=device, dtype=dtype)
        extra = float(self.release_finger_weight)
        if extra <= 1.0 or not instructions:
            return gate
        if len(instructions) != batch_size:
            raise ValueError(
                f"Expected {batch_size} instructions for release finger weighting, got {len(instructions)}"
            )
        pinch = int(self.pinch_dim)
        scoop = int(self.scoop_dim)
        for row, instruction in enumerate(instructions):
            if "release" not in str(instruction).lower():
                continue
            if 0 <= pinch < action_dim:
                gate[row, pinch] = extra
            if 0 <= scoop < action_dim:
                gate[row, scoop] = extra
        return gate

    def _release_row_mask(
        self,
        instructions: Optional[Sequence[str]],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if not instructions:
            return mask
        if len(instructions) != batch_size:
            raise ValueError(
                f"Expected {batch_size} instructions for release mask, got {len(instructions)}"
            )
        for row, instruction in enumerate(instructions):
            mask[row] = "release" in str(instruction).lower()
        return mask

    def _close_row_mask(
        self,
        instructions: Optional[Sequence[str]],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if not instructions:
            return mask
        if len(instructions) != batch_size:
            raise ValueError(
                f"Expected {batch_size} instructions for grasp-close mask, got {len(instructions)}"
            )
        for row, instruction in enumerate(instructions):
            text = str(instruction).lower().strip()
            if self.grasp_close_scope == "grasp_command":
                mask[row] = text in {
                    "grasp the red item",
                    "pinch the red item",
                    "scoop the red item",
                }
                continue
            if "release" in text:
                continue
            mask[row] = ("grasp" in text) or ("pinch" in text) or ("scoop" in text)
        return mask

    def _orient_roll_gate(
        self,
        instructions: Optional[Sequence[str]],
        batch_size: int,
        action_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gate = torch.ones(batch_size, action_dim, device=device, dtype=dtype)
        roll_extra = float(self.orient_roll_weight)
        finger_scale = float(self.orient_finger_scale)
        if (roll_extra <= 1.0 and abs(finger_scale - 1.0) < 1e-8) or not instructions:
            return gate
        if len(instructions) != batch_size:
            raise ValueError(
                f"Expected {batch_size} instructions for orient roll weighting, got {len(instructions)}"
            )
        roll = int(self.roll_dim)
        pinch = int(self.pinch_dim)
        scoop = int(self.scoop_dim)
        thumb = scoop + 1
        for row, instruction in enumerate(instructions):
            if "rotate" not in str(instruction).lower():
                continue
            if roll_extra > 1.0 and 0 <= roll < action_dim:
                gate[row, roll] = roll_extra
            if abs(finger_scale - 1.0) >= 1e-8:
                for dim in (pinch, scoop, thumb):
                    if 0 <= dim < action_dim:
                        gate[row, dim] = finger_scale
        return gate

    def _action_sample_weights(
        self,
        pred: torch.Tensor,
        instructions: Optional[Sequence[str]],
    ) -> torch.Tensor:
        dim_weights = self.action_dim_weights
        if dim_weights.numel() == 0:
            dim_weights = torch.ones(pred.shape[-1], device=pred.device, dtype=pred.dtype)
        elif dim_weights.numel() != pred.shape[-1]:
            raise ValueError(
                f"OpenVLA action dim weights have {dim_weights.numel()} entries, expected {pred.shape[-1]}"
            )
        else:
            dim_weights = dim_weights.to(device=pred.device, dtype=pred.dtype)
        gate = self._instruction_finger_gate(
            instructions,
            pred.shape[0],
            pred.shape[-1],
            pred.device,
            pred.dtype,
        )
        release_gate = self._release_finger_gate(
            instructions,
            pred.shape[0],
            pred.shape[-1],
            pred.device,
            pred.dtype,
        )
        orient_gate = self._orient_roll_gate(
            instructions,
            pred.shape[0],
            pred.shape[-1],
            pred.device,
            pred.dtype,
        )
        weights = dim_weights.view(1, -1) * gate * release_gate * orient_gate
        return weights / weights.mean().clamp_min(1e-6)

    def _compute_action_loss(
        self,
        predicted_actions: torch.Tensor,
        target_actions: torch.Tensor,
        instructions: Optional[Sequence[str]] = None,
    ) -> torch.Tensor:
        pred = predicted_actions.float()
        target = target_actions.float()
        if self.loss_type in {"current_mse", "current_z_mse"}:
            pred = pred[:, :1]
            target = target[:, :1]

        weights = self._action_sample_weights(pred, instructions).unsqueeze(1)
        if self.loss_type == "l1":
            residual = (pred - target).abs()
            action_loss = (residual * weights).mean()
        elif self.loss_type in {"mse", "current_mse"}:
            residual = (pred - target).pow(2)
            action_loss = (residual * weights).mean()
        elif self.loss_type in {"z_mse", "current_z_mse"}:
            if self.action_loss_std.numel() != pred.shape[-1]:
                raise ValueError(
                    f"{self.loss_type} requires action loss stats for {pred.shape[-1]} dims; "
                    f"got {self.action_loss_std.numel()}"
                )
            scale = self.action_loss_std.to(device=pred.device, dtype=pred.dtype)
            scale = scale.clamp_min(float(self.loss_std_floor)).view(1, 1, -1)
            residual = ((pred - target) / scale).pow(2)
            action_loss = (residual * weights).mean()
        else:
            raise ValueError(f"Unsupported OpenVLA action loss type: {self.loss_type}")

        extra: Dict[str, torch.Tensor] = {}
        finger_dims = [
            dim for dim in (int(self.pinch_dim), int(self.scoop_dim)) if 0 <= dim < pred.shape[-1]
        ]
        open_weight = float(self.release_open_weight)
        if open_weight > 0.0:
            release_mask = self._release_row_mask(instructions, pred.shape[0], pred.device)
            if bool(release_mask.any()) and finger_dims:
                # Higher pinch/scoop = more closed. Penalize staying more closed than GT.
                hinge = torch.relu(pred - target)[:, :, finger_dims]
                release_open_loss = hinge[release_mask].mean()
            else:
                release_open_loss = pred.new_zeros(())
            action_loss = action_loss + open_weight * release_open_loss
            extra["openvla_release_open_loss"] = release_open_loss
        close_weight = float(self.grasp_close_weight)
        if close_weight > 0.0:
            close_mask = self._close_row_mask(instructions, pred.shape[0], pred.device)
            if bool(close_mask.any()) and finger_dims:
                # Penalize staying more open than GT on close/hold instructions.
                hinge = torch.relu(target - pred)[:, :, finger_dims]
                grasp_close_loss = hinge[close_mask].mean()
            else:
                grasp_close_loss = pred.new_zeros(())
            action_loss = action_loss + close_weight * grasp_close_loss
            extra["openvla_grasp_close_loss"] = grasp_close_loss
        return action_loss, extra

    def forward(
        self,
        neural_embeddings: torch.Tensor,
        neural_mask: torch.Tensor,
        openvla_batch: Mapping[str, Any],
        replace_mask: Optional[torch.Tensor] = None,
        return_predictions: bool = False,
        instructions: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = self._module_device(self.vla)
        input_ids = openvla_batch["input_ids"].to(device, non_blocking=True)
        attention_mask = openvla_batch["attention_mask"].to(device, non_blocking=True)
        labels = openvla_batch["labels"].to(device, non_blocking=True)
        raw_target_actions = openvla_batch["actions"].to(device, non_blocking=True)

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        with autocast_context:
            input_embeddings = self.vla.get_input_embeddings()(input_ids)
            raw_target_actions = raw_target_actions.to(dtype=input_embeddings.dtype)
            target_actions = self._normalize_actions(raw_target_actions)
            pixel_values = openvla_batch["pixel_values"].to(
                device=device,
                dtype=input_embeddings.dtype,
                non_blocking=True,
            )
            all_actions_mask = self.vla._process_action_masks(labels)
            prompt_metrics: Dict[str, torch.Tensor] = {}
            if self.conditioning_mode == "prepend_neural":
                input_embeddings, attention_mask, labels, all_actions_mask, language_embeddings, prompt_mask = (
                    self._prepend_neural_prompt_embeddings(
                        input_embeddings,
                        attention_mask,
                        labels,
                        all_actions_mask,
                        neural_embeddings,
                        neural_mask,
                    )
                )
                prompt_metrics["openvla_neural_prompt_tokens"] = prompt_mask.float().sum(dim=1).mean()
                prompt_metrics["openvla_text_prompt_tokens"] = (~all_actions_mask).float().sum(dim=1).mean()
            else:
                input_embeddings, language_embeddings = self._splice_neural_language_embeddings(
                    input_embeddings,
                    all_actions_mask,
                    neural_embeddings,
                    neural_mask if replace_mask is None else replace_mask,
                )

            projected_patch_embeddings = self.vla._process_vision_features(
                pixel_values,
                language_embeddings,
                self.use_film,
            )
            proprio = openvla_batch.get("proprio")
            if self.use_proprio and self.proprio_projector is not None and proprio is not None:
                projected_patch_embeddings = self.vla._process_proprio_features(
                    projected_patch_embeddings,
                    proprio.to(device=device, dtype=projected_patch_embeddings.dtype, non_blocking=True),
                    self.proprio_projector,
                )

            input_embeddings = input_embeddings * (~all_actions_mask).unsqueeze(-1)
            multimodal_embeddings, multimodal_attention_mask = self.vla._build_multimodal_attention(
                input_embeddings,
                projected_patch_embeddings,
                attention_mask,
            )
            multimodal_labels = self.vla._build_multimodal_labels(labels, projected_patch_embeddings)
            output = self.vla.language_model(
                input_ids=None,
                attention_mask=multimodal_attention_mask,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=multimodal_embeddings,
                labels=multimodal_labels,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            ground_truth_token_ids = labels[:, 1:]
            current_action_mask = self.get_current_action_mask(ground_truth_token_ids)
            next_actions_mask = self.get_next_actions_mask(ground_truth_token_ids)
            text_hidden_states = output.hidden_states[-1][:, projected_patch_embeddings.shape[1] : -1]
            action_token_mask = current_action_mask | next_actions_mask
            actions_hidden_states = text_hidden_states[action_token_mask].reshape(
                input_ids.shape[0],
                target_actions.shape[1] * target_actions.shape[2],
                -1,
            )
            predicted_actions = self._head(self.action_head).predict_action(actions_hidden_states)
            action_loss, action_loss_metrics = self._compute_action_loss(
                predicted_actions,
                target_actions,
                instructions=instructions,
            )

        residual = predicted_actions.float() - target_actions.float()
        metrics = {
            "openvla_action_loss": action_loss,
            "openvla_action_raw_mse": residual.pow(2).mean(),
            "openvla_action_mae": residual.abs().mean(),
            "openvla_action_rmse": residual.pow(2).mean().sqrt(),
            "openvla_curr_action_l1": torch.nn.functional.l1_loss(
                predicted_actions[:, 0].float(),
                target_actions[:, 0].float(),
            ),
            "openvla_finger_gate_weight": predicted_actions.new_tensor(float(self.finger_gate_weight)),
            "openvla_release_finger_weight": predicted_actions.new_tensor(float(self.release_finger_weight)),
            "openvla_release_open_weight": predicted_actions.new_tensor(float(self.release_open_weight)),
            "openvla_grasp_close_weight": predicted_actions.new_tensor(float(self.grasp_close_weight)),
            "openvla_orient_roll_weight": predicted_actions.new_tensor(float(self.orient_roll_weight)),
            "openvla_orient_finger_scale": predicted_actions.new_tensor(float(self.orient_finger_scale)),
        }
        metrics.update(action_loss_metrics)
        metrics.update(prompt_metrics)
        if target_actions.shape[1] > 1:
            metrics["openvla_next_actions_l1"] = torch.nn.functional.l1_loss(
                predicted_actions[:, 1:].float(),
                target_actions[:, 1:].float(),
            )
        if return_predictions:
            predicted_raw = self._unnormalize_actions(predicted_actions.float())
            return action_loss, metrics, predicted_raw, raw_target_actions.float()
        return action_loss, metrics


class SpikeEpisodeDataset(Dataset):
    def __init__(
        self,
        episodes: Sequence[SpikeEpisode],
        language_cache: Any,
        openvla_action_builder: Optional[OpenVLAActionBatchBuilder] = None,
        language_alignment_target: str = "full_prompt",
        openvla_action_replace_span: str = "full_prompt",
    ) -> None:
        self.episodes = list(episodes)
        self.language_cache = language_cache
        self.openvla_action_builder = openvla_action_builder
        if language_alignment_target not in {"full_prompt", "instruction"}:
            raise ValueError(f"Unsupported language_alignment_target: {language_alignment_target}")
        if openvla_action_replace_span not in {"full_prompt", "instruction"}:
            raise ValueError(f"Unsupported openvla_action_replace_span: {openvla_action_replace_span}")
        self.language_alignment_target = language_alignment_target
        self.openvla_action_replace_span = openvla_action_replace_span

    def _language_mask(self, instruction: str, mode: str) -> torch.Tensor:
        if mode == "instruction":
            return self.language_cache.instruction_masks[instruction]
        return self.language_cache.masks[instruction]

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        episode = self.episodes[index]
        instruction = episode.instruction
        sample = {
            "unit_tokens": torch.from_numpy(episode.unit_tokens.astype(np.int64, copy=False)),
            "timestamps": torch.from_numpy(episode.timestamps.astype(np.float32, copy=False)),
            "target_embeddings": self.language_cache.embeddings[instruction],
            "target_mask": self._language_mask(instruction, self.language_alignment_target),
            "replace_mask": self._language_mask(instruction, self.openvla_action_replace_span),
            "instruction": instruction,
            "instruction_mask": self.language_cache.instruction_masks[instruction],
            "instruction_id": torch.tensor(self.language_cache.instruction_to_id[instruction], dtype=torch.long),
        }
        if episode.input_mask is not None:
            sample["input_mask"] = torch.from_numpy(episode.input_mask.astype(np.bool_, copy=False))
        if episode.token_types is not None:
            sample["token_types"] = torch.from_numpy(episode.token_types.astype(np.int64, copy=False))
        if episode.target_action is not None:
            sample["target_action"] = torch.from_numpy(episode.target_action.astype(np.float32, copy=False))
        if self.openvla_action_builder is not None:
            sample["openvla"] = self.openvla_action_builder(episode)
        return sample


def load_spike_neural_bridge_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Tuple[SpikeNeuralLanguageBridge, Dict[str, Any]]:
    payload = torch.load(Path(path).expanduser(), map_location=map_location, weights_only=False)
    config = SpikeNeuralEncoderConfig(**payload["config"])
    model = SpikeNeuralLanguageBridge(config)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload


def parse_openvla_lora_target_modules(value: str) -> str | List[str]:
    value = str(value).strip()
    if value == "all-linear":
        return value
    return [item.strip() for item in value.split(",") if item.strip()]


def apply_trainable_openvla_lora(vla: nn.Module, args: argparse.Namespace) -> Dict[str, Any]:
    if not bool(args.openvla_lora_enable):
        return {}
    from peft import LoraConfig, TaskType, get_peft_model

    if getattr(vla.language_model, "peft_config", None):
        raise ValueError("OpenVLA language_model already has a PEFT adapter; refusing to wrap it twice")
    target_modules = parse_openvla_lora_target_modules(args.openvla_lora_target_modules)
    config = LoraConfig(
        r=int(args.openvla_lora_rank),
        lora_alpha=int(args.openvla_lora_alpha),
        target_modules=target_modules,
        lora_dropout=float(args.openvla_lora_dropout),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    vla.language_model = get_peft_model(vla.language_model, config)
    return {
        "rank": int(args.openvla_lora_rank),
        "alpha": int(args.openvla_lora_alpha),
        "dropout": float(args.openvla_lora_dropout),
        "target_modules": target_modules,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def apply_openvla_lora_from_bridge_checkpoint(
    vla: nn.Module,
    bridge_checkpoint: str | Path,
    train: bool = False,
) -> bool:
    payload = torch.load(Path(bridge_checkpoint).expanduser(), map_location="cpu", weights_only=False)
    state_dict = payload.get("openvla_lora_state_dict")
    config_payload = payload.get("openvla_lora_config")
    if not state_dict or not config_payload:
        return False

    from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict

    if not getattr(vla.language_model, "peft_config", None):
        config = LoraConfig(
            r=int(config_payload["rank"]),
            lora_alpha=int(config_payload["alpha"]),
            target_modules=(
                parse_openvla_lora_target_modules(config_payload["target_modules"])
                if isinstance(config_payload.get("target_modules"), str)
                else list(config_payload["target_modules"])
            ),
            lora_dropout=float(config_payload.get("dropout", 0.0)),
            bias=str(config_payload.get("bias", "none")),
            task_type=TaskType.CAUSAL_LM,
        )
        vla.language_model = get_peft_model(vla.language_model, config)
    set_peft_model_state_dict(vla.language_model, state_dict)
    vla.language_model.train(bool(train))
    return True


def openvla_lora_state_payload(
    openvla_action_loss_model: Optional["FrozenOpenVLAActionLoss"],
) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, Any]]]:
    if openvla_action_loss_model is None or not getattr(openvla_action_loss_model, "train_vla_lora", False):
        return None, None
    from peft import get_peft_model_state_dict

    state = get_peft_model_state_dict(openvla_action_loss_model.vla.language_model)
    state_cpu = {key: value.detach().cpu() for key, value in state.items()}
    config = dict(getattr(openvla_action_loss_model, "openvla_lora_config", {}) or {})
    return state_cpu, config


def _module_state_dict_cpu(module: nn.Module) -> Dict[str, torch.Tensor]:
    base = module.module if hasattr(module, "module") else module
    return {key: value.detach().cpu() for key, value in base.state_dict().items()}


def openvla_component_state_payload(
    openvla_action_loss_model: Optional["FrozenOpenVLAActionLoss"],
) -> Dict[str, Any]:
    if openvla_action_loss_model is None:
        return {}
    payload: Dict[str, Any] = {}
    if getattr(openvla_action_loss_model, "train_action_head", False):
        payload["openvla_action_head_state_dict"] = _module_state_dict_cpu(openvla_action_loss_model.action_head)
    if (
        getattr(openvla_action_loss_model, "train_proprio_projector", False)
        and openvla_action_loss_model.proprio_projector is not None
    ):
        payload["openvla_proprio_projector_state_dict"] = _module_state_dict_cpu(
            openvla_action_loss_model.proprio_projector
        )
    if payload:
        payload["openvla_component_config"] = {
            "train_action_head": bool(getattr(openvla_action_loss_model, "train_action_head", False)),
            "train_proprio_projector": bool(getattr(openvla_action_loss_model, "train_proprio_projector", False)),
            "use_proprio": bool(getattr(openvla_action_loss_model, "use_proprio", False)),
        }
    return payload


def apply_openvla_component_states_from_bridge_checkpoint(
    action_head: Optional[nn.Module],
    proprio_projector: Optional[nn.Module],
    bridge_checkpoint: str | Path,
) -> Dict[str, bool]:
    payload = torch.load(Path(bridge_checkpoint).expanduser(), map_location="cpu", weights_only=False)
    loaded = {"action_head": False, "proprio_projector": False}
    action_state = payload.get("openvla_action_head_state_dict")
    if action_state is not None and action_head is not None:
        base = action_head.module if hasattr(action_head, "module") else action_head
        base.load_state_dict(action_state)
        loaded["action_head"] = True
    proprio_state = payload.get("openvla_proprio_projector_state_dict")
    if proprio_state is not None and proprio_projector is not None:
        base = proprio_projector.module if hasattr(proprio_projector, "module") else proprio_projector
        base.load_state_dict(proprio_state)
        loaded["proprio_projector"] = True
    return loaded


def save_spike_neural_bridge_checkpoint(
    path: str | Path,
    model: SpikeNeuralLanguageBridge,
    metadata: Optional[Mapping[str, Any]] = None,
    openvla_action_loss_model: Optional["FrozenOpenVLAActionLoss"] = None,
) -> None:
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "metadata": dict(metadata or {}),
    }
    lora_state, lora_config = openvla_lora_state_payload(openvla_action_loss_model)
    if lora_state is not None and lora_config is not None:
        payload["openvla_lora_state_dict"] = lora_state
        payload["openvla_lora_config"] = lora_config
    payload.update(openvla_component_state_payload(openvla_action_loss_model))
    torch.save(payload, output_path)


def action_bin_seconds(
    action_times: Optional[np.ndarray],
    step_idx: int,
    duration: Optional[float] = None,
    fallback: float = DEFAULT_ACTION_BIN_SECONDS,
) -> float:
    """Length of the action bin that starts at step_idx, usually one 20 ms control step."""
    fallback = max(float(fallback), 1e-6)
    if action_times is None:
        return fallback
    times = np.asarray(action_times, dtype=np.float64).reshape(-1)
    if times.size <= 0:
        return fallback
    index = min(max(int(step_idx), 0), int(times.size) - 1)
    current = float(times[index])
    if index + 1 < times.size:
        delta = float(times[index + 1]) - current
        if np.isfinite(delta) and delta > 1e-6:
            return float(delta)
    if duration is not None:
        remaining = float(duration) - current
        if np.isfinite(remaining) and remaining > 1e-6:
            return float(min(fallback, remaining))
    return fallback


def causal_window_spec(
    action_time: float,
    *,
    window_seconds: float,
    mode: str,
    time_origin: str,
    bin_seconds: float,
    duration: float,
    sequence_length: float,
    chunk_seconds: float = 0.16,
) -> Tuple[float, float, float, float, float]:
    """Return window_start, window_end, origin, timestamp_min, timestamp_max."""
    mode = mode if mode in CAUSAL_WINDOW_MODES else "lookback"
    t = float(action_time)
    dt = max(float(bin_seconds), 1e-6)
    window_seconds = max(float(window_seconds), 1e-6)
    duration = max(float(duration), 1e-6)
    sequence_length = max(float(sequence_length), 1e-6)

    if mode == "chunk_prefix":
        if not np.isfinite(chunk_seconds) or chunk_seconds <= 0.0:
            raise ValueError("chunk_seconds must be positive and finite")
        window_start = 0.0
        window_end = t + float(chunk_seconds)
    elif mode == "same_bin":
        window_start = t
        window_end = min(t + dt, duration)
    elif mode == "prefix":
        window_start = 0.0
        window_end = min(t + dt, duration)
    else:
        window_start = t - window_seconds
        window_end = t

    if mode in {"prefix", "same_bin", "chunk_prefix"}:
        origin = 0.0
        timestamp_min = 0.0
        timestamp_max = sequence_length
    elif time_origin == "action":
        origin = t
        timestamp_min = -window_seconds
        timestamp_max = 0.0
    else:
        origin = window_start
        timestamp_min = 0.0
        timestamp_max = window_seconds
    return window_start, window_end, origin, timestamp_min, timestamp_max


class SpikeNeuralEmbeddingProvider:
    """Returns sparse-spike neural language embeddings for closed-loop eval rows."""

    def __init__(
        self,
        bridge_checkpoint: str | Path,
        neural_dataset_dir: str | Path,
        language_checkpoint: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        cache_embeddings: bool = True,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model, self.payload = load_spike_neural_bridge_checkpoint(bridge_checkpoint, map_location="cpu")
        self.model.to(self.device)
        self.model.eval()
        self.cache_embeddings = bool(cache_embeddings)
        self._embedding_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self._language_mask_cache: Dict[str, torch.Tensor] = {}

        metadata = self.payload.get("metadata", {})
        training_args = metadata.get("args", {})
        if not isinstance(training_args, Mapping):
            training_args = {}
        self.causal_action_windows = bool(training_args.get("causal_action_windows", False))
        self.causal_window_seconds = float(
            training_args.get("causal_window_seconds")
            or self.model.config.sequence_length
            or 0.0
        )
        self.causal_window_time_origin = str(
            training_args.get("causal_window_time_origin") or "window_start"
        )
        if self.causal_window_time_origin not in {"window_start", "action"}:
            self.causal_window_time_origin = "window_start"
        self.causal_window_mode = str(training_args.get("causal_window_mode") or "lookback")
        self.causal_chunk_seconds = float(training_args.get("causal_chunk_seconds", 0.16))
        if self.causal_window_mode not in CAUSAL_WINDOW_MODES:
            self.causal_window_mode = "lookback"
        self.openvla_action_replace_span = str(
            training_args.get("openvla_action_replace_span")
            or metadata.get("openvla_action_replace_span")
            or "full_prompt"
        )
        if self.openvla_action_replace_span not in {"full_prompt", "instruction"}:
            self.openvla_action_replace_span = "full_prompt"

        self.unit_to_token = {str(key): int(value) for key, value in metadata.get("unit_to_token", {}).items()}
        if not self.unit_to_token:
            raise ValueError("Spike neural checkpoint metadata does not contain unit_to_token")

        self.language_checkpoint = str(language_checkpoint or metadata.get("language_checkpoint", ""))
        self.tokenizer = None
        self._length_cache: Dict[str, int] = {}
        if self.language_checkpoint:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.language_checkpoint, trust_remote_code=True)

        self.episodes = self._load_episode_index(neural_dataset_dir)
        if not self.episodes:
            raise RuntimeError(f"No neural episodes found in {neural_dataset_dir}")

    def _load_episode_index(self, neural_dataset_dir: str | Path) -> List[Dict[str, Any]]:
        episodes: List[Dict[str, Any]] = []
        for example_idx, example in enumerate(iter_examples(neural_dataset_dir, "train")):
            metadata = example.get("episode_metadata", {})
            neural = example.get("neural", {})
            if not isinstance(metadata, Mapping) or not isinstance(neural, Mapping):
                continue

            row_start = int(np.asarray(metadata.get("row_start", 0)).item())
            row_stop = int(np.asarray(metadata.get("row_stop", row_start + 1)).item())
            neural_start = float(np.asarray(neural.get("start", 0.0)).item())
            neural_end = float(np.asarray(neural.get("end", self.model.config.sequence_length)).item())
            duration = max(neural_end - neural_start, 1e-6)
            step_actions = step_action_array(example)
            if step_actions is not None:
                step_action_times = step_time_array(example, int(step_actions.shape[0]), duration, origin=neural_start)
                action_stop = action_stop_from_step_times(step_action_times, duration)
            else:
                step_action_times = None
                action_stop = None

            unit_vocab_tokens = unit_ids_to_tokens(neural.get("unit_ids", []), self.unit_to_token)
            unit_tokens, timestamps = normalize_spikes(
                neural["spike_unit_index"],
                neural["spike_timestamps"],
                neural.get("unit_ids", []),
                neural_start,
                neural_end,
                self.unit_to_token,
                10**9 if self.causal_window_mode == "chunk_prefix" else int(self.model.config.max_spikes),
                None if self.causal_window_mode == "chunk_prefix" else float(self.model.config.sequence_length),
                action_stop=None if self.causal_window_mode == "chunk_prefix" else action_stop,
            )
            raw_unit_tokens = unit_tokens.astype(np.int64, copy=True)
            raw_timestamps = timestamps.astype(np.float32, copy=True)
            token_types = np.full(unit_tokens.shape[0], INPUT_TOKEN_TYPE_SPIKE, dtype=np.int64)
            input_mask = (unit_tokens > 0).astype(np.bool_)
            unit_tokens, timestamps, token_types, input_mask = add_start_end_unit_tokens(
                unit_tokens,
                timestamps,
                token_types,
                input_mask,
                unit_vocab_tokens,
                float(self.model.config.sequence_length),
                timestamp_min=float(self.model.config.timestamp_min),
            )
            episodes.append(
                {
                    "row_start": row_start,
                    "row_stop": row_stop,
                    "unit_tokens": unit_tokens,
                    "timestamps": timestamps,
                    "token_types": token_types,
                    "input_mask": input_mask,
                    "raw_unit_tokens": raw_unit_tokens,
                    "raw_timestamps": raw_timestamps,
                    "unit_vocab_tokens": unit_vocab_tokens,
                    "step_action_times": step_action_times,
                    "duration": duration,
                    "source": f"{Path(neural_dataset_dir).name}:{example_idx}",
                }
            )
        episodes.sort(key=lambda item: (item["row_start"], item["row_stop"]))
        return episodes

    def _episode_for_row(self, row_idx: int) -> Dict[str, Any]:
        for episode in self.episodes:
            if int(episode["row_start"]) <= row_idx < int(episode["row_stop"]):
                return episode
        if row_idx < int(self.episodes[0]["row_start"]):
            return self.episodes[0]
        return self.episodes[-1]

    def _length_for_instruction(self, instruction: str) -> int:
        if instruction in self._length_cache:
            return self._length_cache[instruction]
        if self.tokenizer is None:
            length = int(self.model.config.num_latents)
        else:
            length = len(token_ids_for_instruction(self.tokenizer, instruction))
        length = min(length, int(self.model.config.num_latents))
        self._length_cache[instruction] = length
        return length

    def get_language_mask(self, instruction: str) -> Optional[torch.Tensor]:
        if self.openvla_action_replace_span != "instruction":
            return None
        key = str(instruction)
        if key in self._language_mask_cache:
            return self._language_mask_cache[key]
        length = self._length_for_instruction(instruction)
        if self.tokenizer is None:
            mask = torch.ones(length, dtype=torch.bool)
        else:
            mask = torch.tensor(instruction_span_mask_for_instruction(self.tokenizer, instruction), dtype=torch.bool)
            mask = mask[:length]
            if int(mask.numel()) < length:
                mask = torch.cat([mask, torch.zeros(length - int(mask.numel()), dtype=torch.bool)])
        self._language_mask_cache[key] = mask
        return mask

    def _action_time_for_row(self, episode: Dict[str, Any], row_idx: int) -> float:
        row_start = int(episode["row_start"])
        row_stop = int(episode["row_stop"])
        offset = max(0, int(row_idx) - row_start)
        step_action_times = episode.get("step_action_times")
        if step_action_times is not None:
            times = np.asarray(step_action_times, dtype=np.float32).reshape(-1)
            if times.size > 0:
                return float(times[min(offset, int(times.size) - 1)])

        duration = max(float(episode.get("duration", self.causal_window_seconds)), 1e-6)
        row_count = max(row_stop - row_start, 1)
        return float(min(max(offset, 0) * duration / row_count, duration))

    def _step_offset_for_row(self, episode: Dict[str, Any], row_idx: int) -> int:
        row_start = int(episode["row_start"])
        offset = max(0, int(row_idx) - row_start)
        step_action_times = episode.get("step_action_times")
        if step_action_times is None:
            return offset
        times = np.asarray(step_action_times, dtype=np.float32).reshape(-1)
        if times.size <= 0:
            return offset
        return int(min(offset, int(times.size) - 1))

    def _bin_seconds_for_row(self, episode: Dict[str, Any], row_idx: int) -> float:
        duration = max(float(episode.get("duration", self.causal_window_seconds)), 1e-6)
        return action_bin_seconds(
            episode.get("step_action_times"),
            self._step_offset_for_row(episode, row_idx),
            duration=duration,
        )

    def _arrays_for_row(
        self,
        episode: Dict[str, Any],
        row_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.causal_action_windows:
            return (
                episode["unit_tokens"],
                episode["timestamps"],
                episode["token_types"],
                episode["input_mask"],
            )

        window_seconds = max(float(self.causal_window_seconds), 1e-6)
        duration = max(float(episode.get("duration", window_seconds)), 1e-6)
        sequence_length = max(float(self.model.config.sequence_length), 1e-6)

        units = np.asarray(episode["raw_unit_tokens"], dtype=np.int64).reshape(-1)
        timestamps = np.asarray(episode["raw_timestamps"], dtype=np.float32).reshape(-1)
        n = min(units.size, timestamps.size)
        units = units[:n]
        timestamps = timestamps[:n]

        action_time = self._action_time_for_row(episode, row_idx)
        if self.causal_window_mode == "chunk_prefix":
            # Match the 50 Hz rollout frame grid, including episodes whose first
            # recorded action timestamp is slightly after neural episode start.
            action_time = self._step_offset_for_row(episode, row_idx) * DEFAULT_ACTION_BIN_SECONDS
        bin_seconds = self._bin_seconds_for_row(episode, row_idx)
        window_start, window_end, origin, timestamp_min, timestamp_max = causal_window_spec(
            action_time,
            window_seconds=window_seconds,
            mode=self.causal_window_mode,
            time_origin=self.causal_window_time_origin,
            bin_seconds=bin_seconds,
            duration=duration,
            sequence_length=sequence_length,
            chunk_seconds=self.causal_chunk_seconds,
        )
        if self.causal_window_mode == "chunk_prefix":
            in_window = (timestamps >= window_start) & (timestamps < window_end)
        else:
            in_window = (timestamps >= window_start) & (timestamps <= window_end + 1e-6)
        indices = np.flatnonzero(in_window)
        max_spikes = int(self.model.config.max_spikes)
        if max_spikes > 0 and indices.size > max_spikes:
            indices = indices[-max_spikes:]

        if indices.size > 0:
            window_units = units[indices].astype(np.int64, copy=True)
            window_timestamps = (timestamps[indices] - origin).astype(np.float32, copy=False)
            window_timestamps = np.clip(window_timestamps, timestamp_min, timestamp_max).astype(
                np.float32,
                copy=False,
            )
            window_mask = np.ones(indices.size, dtype=np.bool_)
        else:
            first_unit = int(units[0]) if units.size else 0
            first_timestamp = float(timestamps[0]) if timestamps.size else 0.0
            window_units = np.asarray([first_unit], dtype=np.int64)
            window_timestamps = np.asarray(
                [np.clip(first_timestamp - origin, timestamp_min, timestamp_max)],
                dtype=np.float32,
            )
            window_mask = np.zeros(1, dtype=np.bool_)

        window_token_types = np.full(window_units.shape[0], INPUT_TOKEN_TYPE_SPIKE, dtype=np.int64)
        return add_start_end_unit_tokens(
            window_units,
            window_timestamps,
            window_token_types,
            window_mask,
            episode.get("unit_vocab_tokens"),
            timestamp_max,
            timestamp_min=timestamp_min,
        )

    @torch.inference_mode()
    def get(self, row_idx: int, instruction: str) -> torch.Tensor:
        episode = self._episode_for_row(int(row_idx))
        if self.causal_action_windows:
            cache_key = (int(episode["row_start"]), int(row_idx), str(instruction))
        else:
            cache_key = (int(episode["row_start"]), str(instruction))
        if self.cache_embeddings and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        unit_tokens_np, timestamps_np, token_types_np, input_mask_np = self._arrays_for_row(
            episode,
            int(row_idx),
        )
        unit_tokens = torch.from_numpy(unit_tokens_np).long().unsqueeze(0).to(self.device)
        timestamps = torch.from_numpy(timestamps_np).float().unsqueeze(0).to(self.device)
        token_types = torch.from_numpy(token_types_np).long().unsqueeze(0).to(self.device)
        input_mask = torch.from_numpy(input_mask_np).bool().unsqueeze(0).to(self.device)
        embeddings = self.model(unit_tokens, timestamps, input_mask, token_types)[0]
        embeddings = embeddings[: self._length_for_instruction(instruction)].float().cpu()
        if self.cache_embeddings:
            self._embedding_cache[cache_key] = embeddings
        return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_dataset_dir", default=str(BUNDLE_ROOT / 'data/train_neural_rlds_dataset'))
    parser.add_argument("--val_dataset_dir", default=str(BUNDLE_ROOT / 'data/test_neural_rlds_dataset'))
    parser.add_argument("--pretrained_checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out_dir", default=str(BUNDLE_ROOT / 'outputs/training'))
    parser.add_argument("--split", default="train")

    parser.add_argument("--max_spikes", type=int, default=4096)
    parser.add_argument("--sequence_length", type=float, default=1.0)
    parser.add_argument(
        "--timestamp_min",
        type=float,
        default=None,
        help=(
            "Minimum timestamp kept by the encoder. Defaults to the minimum loaded "
            "episode timestamp, capped at 0.0, so pre-start negative spikes are preserved."
        ),
    )
    parser.add_argument("--model_dim", type=int, default=256)
    parser.add_argument("--num_latents", type=int, default=0, help="0 means match OpenVLA prompt length")
    parser.add_argument(
        "--num_encoder_latents",
        type=int,
        default=0,
        help="Optional internal encoder latent count; 0 reuses num_latents.",
    )
    parser.add_argument("--num_heads", type=int, default=8, help="POYO-style latent self-attention heads")
    parser.add_argument("--cross_heads", type=int, default=1, help="POYO-style encoder cross-attention heads")
    parser.add_argument("--dim_head", type=int, default=64, help="Per-head rotary attention dimension")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--llm_projector_hidden_dim",
        type=int,
        default=0,
        help="Hidden dim for nonlinear projection to OpenVLA embedding dim; 0 uses linear.",
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--epoch_offset",
        type=int,
        default=0,
        help="Number of already-completed epochs; logged epoch numbers start at epoch_offset + 1.",
    )
    parser.add_argument(
        "--init_bridge_checkpoint",
        default="",
        help="Optional neural bridge checkpoint to load before training. Optimizer state is not restored.",
    )
    parser.add_argument(
        "--freeze_neural_bridge",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Freeze the neural bridge and train only auxiliary/action-path parameters such as OpenVLA LoRA.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--contrastive_weight", type=float, default=1.0)
    parser.add_argument(
        "--retrieval_ce_weight",
        type=float,
        default=0.0,
        help="Weight for full-language-bank retrieval cross-entropy on pooled neural embeddings.",
    )
    parser.add_argument(
        "--retrieval_ce_label_smoothing",
        type=float,
        default=0.0,
        help="Label smoothing for full-language-bank retrieval cross-entropy.",
    )
    parser.add_argument(
        "--retrieval_ce_logit_scale",
        type=float,
        default=0.0,
        help="Fixed retrieval CE inverse temperature. Values <= 0 use the learned contrastive logit scale.",
    )
    parser.add_argument(
        "--alignment_gap_weight",
        type=float,
        default=0.0,
        help="Weight for margin loss on pooled positive-vs-hard-negative language-bank cosine gap.",
    )
    parser.add_argument(
        "--alignment_gap_margin",
        type=float,
        default=0.1,
        help="Required cosine gap between the positive target and hardest negative target.",
    )
    parser.add_argument(
        "--language_alignment_target",
        choices=["full_prompt", "instruction"],
        default="full_prompt",
        help="Token span used for embedding losses and retrieval pooling.",
    )
    parser.add_argument(
        "--pooled_cosine_weight",
        type=float,
        default=0.0,
        help="Weight for direct cosine alignment between pooled neural and pooled language embeddings.",
    )
    parser.add_argument(
        "--pooled_mp_contrastive_weight",
        type=float,
        default=0.0,
        help="Weight for BIT-style symmetric multi-positive contrastive loss on pooled neural/text embeddings.",
    )
    parser.add_argument(
        "--pooled_mp_contrastive_logit_scale",
        type=float,
        default=0.0,
        help="Fixed pooled multi-positive inverse temperature. Values <= 0 use the learned logit scale.",
    )
    parser.add_argument(
        "--pooled_alignment_dim",
        type=int,
        default=0,
        help=(
            "Optional BIT-style dimension for pooled alignment heads. Values > 0 project pooled "
            "neural/text embeddings to this dim before pooled cosine or pooled MP contrastive loss."
        ),
    )
    parser.add_argument("--token_cosine_weight", type=float, default=1.0)
    parser.add_argument("--token_mse_weight", type=float, default=1.0)
    parser.add_argument("--token_norm_weight", type=float, default=0.1)
    parser.add_argument("--action_weight", type=float, default=0)
    parser.add_argument("--hand_action_weight", type=float, default=8.0)
    parser.add_argument("--action_probe_hidden_dim", type=int, default=512)
    parser.add_argument("--action_columns", default=",".join(DEFAULT_ACTION_COLUMNS))
    parser.add_argument("--action_target_mode", choices=["mean", "first", "last"], default="mean")
    parser.add_argument(
        "--openvla_action_weight",
        type=float,
        default=1.0,
        help="Weight for differentiable frozen OpenVLA-OFT action loss on neural language embeddings.",
    )
    parser.add_argument(
        "--openvla_action_loss_type",
        choices=["l1", "mse", "current_mse", "z_mse", "current_z_mse"],
        default="l1",
        help=(
            "OpenVLA action objective. current_* trains only the first action in the chunk; "
            "z_mse variants divide residuals by train-set per-dimension action std."
        ),
    )
    parser.add_argument(
        "--openvla_action_loss_std_floor",
        type=float,
        default=1e-6,
        help="Minimum per-dimension action std used by z_mse OpenVLA action losses.",
    )
    parser.add_argument(
        "--openvla_hand_action_weight",
        type=float,
        default=1.0,
        help=(
            "Relative OpenVLA L1 weight for pinch/scoop/thumb vs xyz. "
            "Roll is controlled separately by --openvla_roll_action_weight. "
            "1.0 is uniform; 8.0 upweights fingers. Applied after mean-normalization."
        ),
    )
    parser.add_argument(
        "--openvla_roll_action_weight",
        type=float,
        default=1.0,
        help="Relative OpenVLA L1 weight for roll vs xyz. Use 1.0 to leave roll unboosted.",
    )
    parser.add_argument(
        "--openvla_scoop_action_weight",
        type=float,
        default=0.0,
        help=(
            "If > 0, static OpenVLA L1 weight for scoop only. "
            "0 uses --openvla_hand_action_weight for scoop as well."
        ),
    )
    parser.add_argument(
        "--openvla_finger_gate_weight",
        type=float,
        default=0.0,
        help=(
            "Extra OpenVLA L1 multiplier on instruction-relevant finger dims. "
            "scoop→scoop, pinch→pinch, grasp/release→both. Values <= 1 disable gating."
        ),
    )
    parser.add_argument(
        "--openvla_release_finger_weight",
        type=float,
        default=0.0,
        help=(
            "Extra OpenVLA L1 multiplier on pinch and scoop for release instructions only. "
            "Values <= 1 disable."
        ),
    )
    parser.add_argument(
        "--openvla_release_open_weight",
        type=float,
        default=0.0,
        help=(
            "Weight for a one-sided Release term: relu(pred - target) on pinch/scoop. "
            "Penalizes staying more closed than GT. 0 disables."
        ),
    )
    parser.add_argument(
        "--openvla_grasp_close_weight",
        type=float,
        default=0.0,
        help=(
            "Weight for a one-sided close term: relu(target - pred) on pinch/scoop "
            "for close-scope instructions (not release). Penalizes staying more open than GT."
        ),
    )
    parser.add_argument(
        "--openvla_grasp_close_scope",
        choices=["keyword", "grasp_command"],
        default="keyword",
        help=(
            "Which rows get the Grasp close hinge. keyword: any grasp/pinch/scoop "
            "(includes Carry/Orient2 keep/while). grasp_command: only "
            "'grasp/pinch/scoop the red item'."
        ),
    )
    parser.add_argument(
        "--openvla_orient_roll_weight",
        type=float,
        default=0.0,
        help=(
            "Extra OpenVLA L1 multiplier on roll for instructions containing 'rotate'. "
            "Values <= 1 disable. Use with --openvla_orient_finger_scale so roll can beat fingers."
        ),
    )
    parser.add_argument(
        "--openvla_orient_finger_scale",
        type=float,
        default=1.0,
        help=(
            "On rotate instructions, multiply pinch/scoop/thumb L1 weights by this. "
            "1.0 keeps the static hand weight; 0.125 cancels an 8x hand weight so roll can win."
        ),
    )
    parser.add_argument("--openvla_oft_root", default=str(BUNDLE_ROOT / 'src/openvla_oft'))
    parser.add_argument("--openvla_action_dataset_name", default="train_rlds_dataset")
    parser.add_argument(
        "--openvla_action_use_proprio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the checkpoint proprio projector for frozen OpenVLA action loss.",
    )
    parser.add_argument(
        "--openvla_action_train_action_head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train the OpenVLA continuous action head inside the neural action loss path.",
    )
    parser.add_argument(
        "--openvla_action_train_proprio_projector",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train the OpenVLA proprio projector inside the neural action loss path.",
    )
    parser.add_argument(
        "--openvla_action_replace_language_embeddings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Replace non-action OpenVLA language-token embeddings with neural embeddings before action prediction.",
    )
    parser.add_argument(
        "--openvla_action_replace_span",
        choices=["full_prompt", "instruction"],
        default="full_prompt",
        help="Token span replaced by neural embeddings inside frozen OpenVLA action prediction.",
    )
    parser.add_argument(
        "--openvla_action_neural_blend_alpha",
        type=float,
        default=1.0,
        help="Blend neural and text embeddings inside frozen OpenVLA action loss; 1.0 is full neural, 0.0 is text.",
    )
    parser.add_argument(
        "--openvla_action_conditioning_mode",
        choices=["replace_language", "prepend_neural"],
        default="replace_language",
        help="How neural embeddings condition OpenVLA action prediction.",
    )
    parser.add_argument(
        "--openvla_action_neural_token_mask_mode",
        choices=["target_mask", "all_latents"],
        default="target_mask",
        help="Which neural output tokens are inserted when --openvla_action_conditioning_mode=prepend_neural.",
    )
    parser.add_argument(
        "--openvla_action_prompt_mode",
        choices=["original", "neural_only", "neural_with_language", "neural_language_dropout"],
        default="original",
        help="Task text passed through the standard OpenVLA 'What action...' prompt.",
    )
    parser.add_argument(
        "--openvla_action_neural_prompt_text",
        default=DEFAULT_NEURAL_INTENTION_TEXT,
        help="Instruction-slot text used by neural prompt modes before optional task language is appended.",
    )
    parser.add_argument(
        "--openvla_action_train_language_dropout",
        type=float,
        default=0.0,
        help="For neural_language_dropout prompt mode, probability of dropping task language during training.",
    )
    parser.add_argument(
        "--openvla_action_val_language_dropout",
        type=float,
        default=None,
        help="Validation language dropout probability. Defaults to train dropout when omitted.",
    )
    parser.add_argument("--openvla_lora_enable", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--openvla_lora_rank", type=int, default=16)
    parser.add_argument("--openvla_lora_alpha", type=int, default=32)
    parser.add_argument("--openvla_lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--openvla_lora_target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LLM module names to receive LoRA adapters.",
    )
    parser.add_argument("--openvla_action_use_film", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--openvla_action_num_images_in_input", type=int, default=1)
    parser.add_argument(
        "--openvla_action_anchor",
        choices=["first", "last", "middle", "target_mode"],
        default="first",
        help=(
            "Which timestep to use when offline OpenVLA action loss is NOT expanded to every step "
            "(see --openvla_offline_step_expand). Causal samples always use their step_index."
        ),
    )
    parser.add_argument(
        "--openvla_offline_step_expand",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When causal windows are off and OpenVLA action loss is on, expand each episode into "
            "one teacher-forced sample per action step: shared full-episode spikes/neural embedding, "
            "ground-truth image/proprio at t, action chunk at t."
        ),
    )
    parser.add_argument(
        "--openvla_offline_action_stride",
        type=int,
        default=8,
        help=(
            "Keep every Nth action step when --openvla_offline_step_expand is enabled. "
            "Default 8 matches the successful OpenVLA closed-loop run "
            "(query_every=8 and NUM_ACTIONS_CHUNK=8)."
        ),
    )
    parser.add_argument(
        "--causal_action_windows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expand each episode into causal samples: neural spikes in [t-W, t] predict action at t.",
    )
    parser.add_argument(
        "--causal_window_seconds",
        type=float,
        default=1.0,
        help="Window W in seconds for --causal_action_windows. Defaults to --sequence_length.",
    )
    parser.add_argument("--causal_action_stride", type=int, default=4, help="Keep every Nth action step in causal window mode.")
    parser.add_argument(
        "--causal_window_time_origin",
        choices=["window_start", "action"],
        default="window_start",
        help=(
            "Timestamp origin for --causal_action_windows. window_start keeps the old [0, W] "
            "timeline; action uses [-W, 0] so causal history remains negative. "
            "Ignored for prefix, same_bin, and chunk_prefix (episode-local times)."
        ),
    )
    parser.add_argument(
        "--causal_window_mode",
        choices=list(CAUSAL_WINDOW_MODES),
        default="lookback",
        help=(
            "How to slice spikes for --causal_action_windows. lookback is the old [t-W, t]; "
            "prefix uses [0, t+dt]; same_bin uses only [t, t+dt]; "
            "chunk_prefix uses [0, t+causal_chunk_seconds) for delayed chunk reconstruction."
        ),
    )
    parser.add_argument(
        "--causal_chunk_seconds", type=float, default=0.16,
        help="Neural lookahead from the 50Hz frame grid for chunk_prefix; 0.16s covers eight actions.",
    )
    parser.add_argument(
        "--openvla_input_preprocessing", choices=["policy", "legacy_raw"], default="policy",
        help="policy shares rollout image/proprio preprocessing; legacy_raw reproduces older bridge training.",
    )
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--max_train_examples", type=int, default=None)
    parser.add_argument("--max_val_examples", type=int, default=None)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--within_session_split",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use only episodes from one session in train_dataset_dir, train on a subset, "
            "and validate on the held-out episodes from that same session."
        ),
    )
    parser.add_argument(
        "--within_session",
        default="",
        help=(
            "Session file, stem, or path to use with --within_session_split. "
            "If empty, the session with the most episodes is selected."
        ),
    )
    parser.add_argument("--within_session_train_fraction", type=float, default=0.8)
    parser.add_argument("--within_session_train_count", type=int, default=None)
    parser.add_argument("--within_session_val_count", type=int, default=None)
    parser.add_argument(
        "--within_session_shuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shuffle selected session episodes before splitting. Default keeps chronological session order.",
    )
    parser.add_argument(
        "--debug_training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run a one-batch training debug probe and exit before the normal training loop.",
    )
    parser.add_argument(
        "--debug_breakpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enter pdb before the debug probe forward/loss call. Use with --debug_training.",
    )
    parser.add_argument("--debug_episode_limit", type=int, default=3)
    parser.add_argument(
        "--debug_optimizer_step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Let the debug probe run optimizer.step() after backward instead of only inspecting gradients.",
    )
    parser.add_argument(
        "--quiet",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable normal training prints and progress bars.",
    )
    parser.add_argument(
        "--print_epoch_metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print the full epoch metrics JSON to the terminal.",
    )
    parser.add_argument("--wandb_project", default="", help="Weights & Biases project name. Empty disables W&B.")
    parser.add_argument("--wandb_entity", default="", help="Optional W&B entity/team.")
    parser.add_argument("--wandb_run_name", default="", help="Optional W&B run name.")
    parser.add_argument("--wandb_group", default="", help="Optional W&B run group.")
    parser.add_argument("--wandb_tags", default="", help="Comma-separated W&B tags.")
    parser.add_argument(
        "--wandb_log_every",
        type=int,
        default=10,
        help="Log train batch metrics to W&B every N optimizer steps. Set <=0 to disable batch logging.",
    )
    parser.add_argument(
        "--wandb_mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B mode used when --wandb_project is set.",
    )

    parser.add_argument("--closed_loop_val", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--closed_loop_val_every", type=int, default=8)
    parser.add_argument("--closed_loop_val_start_epoch", type=int, default=1)
    parser.add_argument("--closed_loop_val_python", default=sys.executable)
    parser.add_argument("--closed_loop_val_script", default="")
    parser.add_argument("--closed_loop_val_data_root_dir", default=str(BUNDLE_ROOT / 'data'))
    parser.add_argument("--closed_loop_val_dataset_name", default="test_rlds_dataset")
    parser.add_argument("--closed_loop_val_neural_dataset_dir", default="")
    parser.add_argument("--closed_loop_val_unnorm_key", default="train_rlds_dataset")
    parser.add_argument("--closed_loop_val_scene", default="")
    parser.add_argument("--closed_loop_val_render_utils_dir", default="")
    parser.add_argument("--closed_loop_val_max_episodes", type=int, default=None)
    parser.add_argument("--closed_loop_val_max_frames_per_episode", type=int, default=None)
    parser.add_argument("--closed_loop_val_sample_stems", default="")
    parser.add_argument("--closed_loop_val_query_every", type=int, default=8)
    parser.add_argument("--closed_loop_val_write_videos", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--closed_loop_val_gl_backend", default="egl")
    parser.add_argument("--closed_loop_val_camera", default="front")
    parser.add_argument("--closed_loop_val_width", type=int, default=256)
    parser.add_argument("--closed_loop_val_height", type=int, default=256)
    parser.add_argument("--closed_loop_val_fps", type=float, default=50.0)
    parser.add_argument("--closed_loop_val_integration_scale", type=float, default=1.0)
    parser.add_argument("--closed_loop_val_action_ema", type=float, default=0.0)
    parser.add_argument("--closed_loop_val_neural_device", default="")
    parser.add_argument(
        "--closed_loop_val_neural_blend_alpha",
        type=float,
        default=None,
        help="Eval-time neural/text blend alpha for closed-loop validation. Defaults to --openvla_action_neural_blend_alpha.",
    )
    parser.add_argument(
        "--best_metric",
        choices=[
            "auto",
            "embedding_val_loss",
            "openvla_action_val_loss",
            "openvla_action_val_r2_per_dim",
            "closed_loop_success_rate",
        ],
        default="openvla_action_val_r2_per_dim",
        help=(
            "Metric used to write best.pt. openvla_action_val_r2_per_dim uses the mean of "
            "the 7 pooled per-dimension R² scores (each dim stacks all queries × chunk steps). "
            "Lower is better internally; R² and success rate are negated."
        ),
    )
    return parser.parse_args()


def decode_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="ignore")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return decode_text(value.item())
        for item in value.reshape(-1).tolist():
            text = decode_text(item).strip()
            if text:
                return text
        return ""
    return str(value)


def metadata_text(metadata: Mapping[str, Any], key: str) -> str:
    return decode_text(metadata.get(key)).strip()


def metadata_int(metadata: Mapping[str, Any], key: str, default: int = -1) -> int:
    value = metadata.get(key)
    if value is None:
        return default
    try:
        array = np.asarray(value)
        if array.shape == ():
            return int(array.item())
        if array.size > 0:
            return int(array.reshape(-1)[0].item())
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def session_candidates_from_metadata(metadata: Mapping[str, Any]) -> Tuple[str, ...]:
    candidates: List[str] = []
    for value in (metadata_text(metadata, "session_file"), metadata_text(metadata, "session_path")):
        if not value:
            continue
        for candidate in (value, Path(value).name, Path(value).stem):
            if candidate and candidate not in candidates:
                candidates.append(candidate)
    return tuple(candidates)


def session_name_from_metadata(metadata: Mapping[str, Any]) -> str:
    session_file = metadata_text(metadata, "session_file")
    if session_file:
        return session_file
    session_path = metadata_text(metadata, "session_path")
    if session_path:
        return Path(session_path).name
    return ""


def matches_session(metadata: Mapping[str, Any], session_filter: Optional[str]) -> bool:
    if not session_filter:
        return True
    needle = str(session_filter).strip()
    if not needle:
        return True
    needle_candidates = {needle, Path(needle).name, Path(needle).stem}
    candidates = session_candidates_from_metadata(metadata)
    if any(candidate in needle_candidates for candidate in candidates):
        return True
    return any(needle in candidate for candidate in candidates)


def episode_sort_key(episode: SpikeEpisode) -> Tuple[str, int, int, str]:
    epoch_index = episode.session_epoch_index if episode.session_epoch_index >= 0 else 10**12
    row_start = episode.row_start if episode.row_start >= 0 else 10**12
    return (episode.session_file, epoch_index, row_start, episode.source)


def episode_session_counts(episodes: Sequence[SpikeEpisode]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for episode in episodes:
        session = episode.session_file or "<unknown>"
        counts[session] = counts.get(session, 0) + 1
    return counts


def collect_session_counts(
    dataset_dir: str | Path,
    split: str,
    session_filter: Optional[str] = None,
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for example in iter_examples(dataset_dir, split):
        metadata = example.get("episode_metadata", {})
        if not isinstance(metadata, Mapping):
            continue
        if session_filter and not matches_session(metadata, session_filter):
            continue
        session = session_name_from_metadata(metadata)
        if not session:
            continue
        counts[session] = counts.get(session, 0) + 1
    return counts


def resolve_within_session_name(
    dataset_dir: str | Path,
    split: str,
    session_filter: Optional[str],
) -> Tuple[str, int]:
    counts = collect_session_counts(dataset_dir, split, session_filter)
    if not counts:
        raise ValueError(
            f"No episodes matched within-session filter {session_filter!r} in {dataset_dir}."
        )
    if session_filter and str(session_filter).strip() and len(counts) > 1:
        options = ", ".join(f"{name} ({count})" for name, count in sorted(counts.items()))
        raise ValueError(f"Within-session filter {session_filter!r} matched multiple sessions: {options}")
    return max(counts.items(), key=lambda item: (item[1], item[0]))


def split_within_session_episodes(
    episodes: Sequence[SpikeEpisode],
    args: argparse.Namespace,
) -> Tuple[List[SpikeEpisode], List[SpikeEpisode]]:
    if len(episodes) < 2:
        raise ValueError("Within-session split needs at least two episodes")

    ordered = list(episodes)
    if args.within_session_shuffle:
        rng = np.random.default_rng(args.seed)
        rng.shuffle(ordered)
    else:
        ordered.sort(key=episode_sort_key)

    if args.within_session_train_count is not None:
        train_count = int(args.within_session_train_count)
        if train_count <= 0 or train_count >= len(ordered):
            raise ValueError(
                f"--within_session_train_count must be between 1 and {len(ordered) - 1}, got {train_count}"
            )
    else:
        train_fraction = float(args.within_session_train_fraction)
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("--within_session_train_fraction must be in (0, 1)")
        train_count = int(math.floor(len(ordered) * train_fraction))
        train_count = max(1, min(train_count, len(ordered) - 1))

    train_episodes = ordered[:train_count]
    val_episodes = ordered[train_count:]

    if args.within_session_val_count is not None:
        val_count = int(args.within_session_val_count)
        if val_count < 0:
            raise ValueError("--within_session_val_count must be non-negative")
        val_episodes = val_episodes[:val_count]
    if args.max_train_examples is not None:
        train_episodes = train_episodes[: int(args.max_train_examples)]
    if args.max_val_examples is not None:
        val_episodes = val_episodes[: int(args.max_val_examples)]

    return train_episodes, val_episodes


def configure_within_session_closed_loop_defaults(
    args: argparse.Namespace,
    val_episodes: Sequence[SpikeEpisode],
) -> None:
    if not args.closed_loop_val:
        return

    if not args.closed_loop_val_neural_dataset_dir:
        args.closed_loop_val_neural_dataset_dir = args.train_dataset_dir
    if args.closed_loop_val_dataset_name == "test_rlds_dataset":
        args.closed_loop_val_dataset_name = "train_rlds_dataset"
    if not args.closed_loop_val_sample_stems:
        sample_stems = [episode.sample_stem for episode in val_episodes if episode.sample_stem]
        if sample_stems:
            args.closed_loop_val_sample_stems = ",".join(sample_stems)


def version_dir(dataset_dir: str | Path) -> Path:
    root = Path(dataset_dir).expanduser()
    if (root / "dataset_info.json").exists():
        return root
    versions = sorted(path for path in root.iterdir() if path.is_dir() and (path / "dataset_info.json").exists())
    if not versions:
        raise FileNotFoundError(f"No TFDS version directory found under {root}")
    return versions[-1]


def iter_examples(dataset_dir: str | Path, split: str) -> Iterable[Mapping[str, Any]]:
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError("tensorflow_datasets is required to read the neural RLDS dataset") from exc

    builder = tfds.builder_from_directory(str(version_dir(dataset_dir)))
    yield from tfds.as_numpy(builder.as_dataset(split=split, shuffle_files=False))


def first_instruction(example: Mapping[str, Any]) -> str:
    steps = example.get("steps", {})
    if isinstance(steps, Mapping) and "language_instruction" in steps:
        instruction = decode_text(steps["language_instruction"])
        if instruction:
            return instruction
    else:
        try:
            first_step = next(iter(steps))
        except (StopIteration, TypeError):
            first_step = None
        if isinstance(first_step, Mapping):
            instruction = decode_text(first_step.get("language_instruction"))
            if instruction:
                return instruction

    metadata = example.get("episode_metadata", {})
    if isinstance(metadata, Mapping):
        instruction = decode_text(metadata.get("primary_task_tag"))
        if instruction:
            return instruction
    return ""


def parse_action_columns(value: str) -> Tuple[str, ...]:
    columns = tuple(part.strip() for part in value.split(",") if part.strip())
    if not columns:
        raise ValueError("--action_columns must contain at least one column name")
    return columns


def unit_label(value: Any) -> str:
    text = decode_text(value)
    return text if text else str(value)


def step_action_array(example: Mapping[str, Any]) -> Optional[np.ndarray]:
    steps = example.get("steps", {})
    actions: List[np.ndarray] = []
    if isinstance(steps, Mapping) and "action" in steps:
        array = np.asarray(steps["action"], dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    try:
        iterator = iter(steps)
    except TypeError:
        return None

    for step in iterator:
        if isinstance(step, Mapping) and "action" in step:
            actions.append(np.asarray(step["action"], dtype=np.float32).reshape(-1))
    if not actions:
        return None
    return np.stack(actions).astype(np.float32)


def _observation_image(observation: Mapping[str, Any]) -> Optional[np.ndarray]:
    for key in ("image_primary", "image"):
        if key in observation:
            image = np.asarray(observation[key])
            if image.ndim == 4:
                image = image[0]
            if image.ndim == 3:
                return image.astype(np.uint8, copy=False)
    return None


def step_observation_arrays(example: Mapping[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    steps = example.get("steps", {})
    images: List[np.ndarray] = []
    proprios: List[np.ndarray] = []

    if isinstance(steps, Mapping):
        observation = steps.get("observation", {})
        if isinstance(observation, Mapping):
            for key in ("image_primary", "image"):
                if key not in observation:
                    continue
                image = np.asarray(observation[key])
                if image.ndim == 3:
                    images.append(image.astype(np.uint8, copy=False))
                elif image.ndim == 4:
                    images.extend(image.astype(np.uint8, copy=False))
                break
            if "proprio" in observation:
                proprio = np.asarray(observation["proprio"], dtype=np.float32)
                if proprio.ndim == 1:
                    proprio = proprio.reshape(1, -1)
                proprios.extend(proprio.reshape(proprio.shape[0], -1))
        image_array = np.stack(images).astype(np.uint8, copy=False) if images else None
        proprio_array = np.stack(proprios).astype(np.float32, copy=False) if proprios else None
        return image_array, proprio_array

    try:
        iterator = iter(steps)
    except TypeError:
        return None, None

    for step in iterator:
        if not isinstance(step, Mapping):
            continue
        observation = step.get("observation", {})
        if not isinstance(observation, Mapping):
            continue
        image = _observation_image(observation)
        if image is not None:
            images.append(image)
        if "proprio" in observation:
            proprios.append(np.asarray(observation["proprio"], dtype=np.float32).reshape(-1))

    image_array = np.stack(images).astype(np.uint8, copy=False) if images else None
    proprio_array = np.stack(proprios).astype(np.float32, copy=False) if proprios else None
    return image_array, proprio_array


def action_chunk_from_steps(
    actions: np.ndarray,
    start_index: int,
    chunk_size: int,
    action_dim: int,
) -> np.ndarray:
    if actions is None or actions.size == 0:
        raise ValueError("Cannot build OpenVLA action chunk without step actions")
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions.reshape(1, -1)
    if actions.shape[-1] < action_dim:
        raise ValueError(f"Action chunk has {actions.shape[-1]} dims, expected at least {action_dim}")
    actions = actions[:, :action_dim]
    start_index = max(0, min(int(start_index), int(actions.shape[0]) - 1))
    chunk = actions[start_index : start_index + int(chunk_size)]
    if chunk.shape[0] < int(chunk_size):
        pad = np.repeat(chunk[-1:], int(chunk_size) - int(chunk.shape[0]), axis=0)
        chunk = np.concatenate([chunk, pad], axis=0)
    return chunk.astype(np.float32, copy=False)


def openvla_anchor_step_index(episode: SpikeEpisode, anchor: str, action_target_mode: str) -> int:
    if episode.step_index >= 0:
        return int(episode.step_index)
    if episode.step_actions is None or episode.step_actions.shape[0] <= 1:
        return 0
    count = int(episode.step_actions.shape[0])
    mode = action_target_mode if anchor == "target_mode" else anchor
    if mode == "last":
        return count - 1
    if mode == "middle" or mode == "mean":
        return count // 2
    return 0


def attach_openvla_action_targets(
    episodes: Sequence[SpikeEpisode],
    chunk_size: int,
    action_dim: int,
    anchor: str,
    action_target_mode: str,
    require_proprio: bool,
) -> None:
    missing: List[str] = []
    for episode in episodes:
        if episode.step_actions is None or episode.step_images is None:
            missing.append(episode.source)
            continue
        step_index = openvla_anchor_step_index(episode, anchor, action_target_mode)
        image_index = max(0, min(step_index, int(episode.step_images.shape[0]) - 1))
        episode.openvla_image = episode.step_images[image_index]
        if episode.step_proprio is not None and episode.step_proprio.shape[0] > 0:
            proprio_index = max(0, min(step_index, int(episode.step_proprio.shape[0]) - 1))
            episode.openvla_proprio = episode.step_proprio[proprio_index]
        elif require_proprio:
            missing.append(episode.source)
            continue
        episode.openvla_actions = action_chunk_from_steps(
            episode.step_actions,
            step_index,
            chunk_size,
            action_dim,
        )
        episode.step_images = None
        episode.step_proprio = None

    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise RuntimeError(f"OpenVLA action loss requested, but {len(missing)} episodes lack image/proprio/action fields: {preview}{suffix}")


def compute_openvla_action_loss_stats(
    episodes: Sequence[SpikeEpisode],
    action_dim: int,
    current_only: bool,
    normalize_fn: Optional[Any] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chunks: List[np.ndarray] = []
    for episode in episodes:
        if episode.openvla_actions is None:
            continue
        actions = np.asarray(episode.openvla_actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        if actions.shape[-1] < action_dim:
            raise ValueError(f"OpenVLA action stats need {action_dim} dims, got {actions.shape[-1]}")
        actions = actions[:, :action_dim]
        chunks.append(actions[:1] if current_only else actions.reshape(-1, action_dim))
    if not chunks:
        raise RuntimeError("Cannot compute OpenVLA action loss stats without attached action chunks")
    stacked = torch.from_numpy(np.concatenate(chunks, axis=0).astype(np.float32, copy=False))
    if normalize_fn is not None:
        stacked = normalize_fn(stacked).float()
    mean = stacked.mean(dim=0).float()
    std = stacked.std(dim=0).float().clamp_min(1e-8)
    return mean, std


def observation_time_value(observation: Any) -> Optional[float]:
    if isinstance(observation, Mapping) and "time" in observation:
        try:
            return float(np.asarray(observation["time"]).item())
        except (TypeError, ValueError):
            return None
    try:
        item = np.asarray(observation).item()
    except (TypeError, ValueError):
        return None
    if isinstance(item, Mapping) and "time" in item:
        try:
            return float(np.asarray(item["time"]).item())
        except (TypeError, ValueError):
            return None
    return None


def relative_step_times(
    raw_times: Sequence[float],
    count: int,
    duration: float,
    origin: Optional[float] = None,
) -> Optional[np.ndarray]:
    if len(raw_times) != count:
        return None
    times = np.asarray(raw_times, dtype=np.float64).reshape(-1)
    finite = np.isfinite(times)
    if times.size != count or not bool(finite.all()):
        return None
    duration = max(float(duration), 1e-6)
    tolerance = max(1e-4, duration * 1e-6)

    def _looks_local(candidate: np.ndarray) -> bool:
        return bool(candidate.min() >= -tolerance and candidate.max() <= duration + tolerance)

    if origin is not None:
        try:
            origin_value = float(origin)
        except (TypeError, ValueError):
            origin_value = float("nan")
        if np.isfinite(origin_value):
            origin_relative = times - origin_value
            if _looks_local(origin_relative):
                return np.clip(origin_relative, 0.0, duration).astype(np.float32)

    if _looks_local(times):
        return np.clip(times, 0.0, duration).astype(np.float32)

    first_relative = times - times[0]
    return np.clip(first_relative, 0.0, duration).astype(np.float32)


def step_time_array(
    example: Mapping[str, Any],
    count: int,
    duration: float,
    origin: Optional[float] = None,
) -> np.ndarray:
    steps = example.get("steps", {})
    duration = max(float(duration), 1e-6)

    if isinstance(steps, Mapping):
        for key in ("time", "timestamp"):
            if key in steps:
                times = relative_step_times(
                    np.asarray(steps[key], dtype=np.float64).reshape(-1),
                    count,
                    duration,
                    origin=origin,
                )
                if times is not None:
                    return times
        observation = steps.get("observation")
        if isinstance(observation, Mapping) and "time" in observation:
            times = relative_step_times(
                np.asarray(observation["time"], dtype=np.float64).reshape(-1),
                count,
                duration,
                origin=origin,
            )
            if times is not None:
                return times
    else:
        raw_times: List[float] = []
        try:
            iterator = iter(steps)
        except TypeError:
            iterator = iter(())
        for step in iterator:
            value: Optional[float] = None
            if isinstance(step, Mapping):
                for key in ("time", "timestamp"):
                    if key in step:
                        try:
                            value = float(np.asarray(step[key]).item())
                        except (TypeError, ValueError):
                            value = None
                        if value is not None:
                            break
                if value is None:
                    value = observation_time_value(step.get("observation"))
            if value is not None:
                raw_times.append(value)
        times = relative_step_times(raw_times, count, duration, origin=origin)
        if times is not None:
            return times

    step = duration / max(int(count), 1)
    return (np.arange(count, dtype=np.float32) * step).astype(np.float32)


def select_action_target(actions: Optional[np.ndarray], mode: str, action_dim: int) -> Optional[np.ndarray]:
    if actions is None or actions.size == 0:
        return None
    if actions.shape[-1] < action_dim:
        raise ValueError(f"Action target has {actions.shape[-1]} dims, expected at least {action_dim}")
    actions = actions[:, :action_dim].astype(np.float32, copy=False)
    if mode == "first":
        target = actions[0]
    elif mode == "last":
        target = actions[-1]
    else:
        target = actions.mean(axis=0)
    return np.asarray(target, dtype=np.float32)

def aggregate_action_target(example: Mapping[str, Any], mode: str, action_dim: int) -> Optional[np.ndarray]:
    return select_action_target(step_action_array(example), mode, action_dim)


def compute_episode_action_stats(
    episodes: Sequence[SpikeEpisode],
    action_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    targets = [episode.target_action for episode in episodes if episode.target_action is not None]
    if not targets:
        raise RuntimeError("Action-aware training requested, but no action targets were loaded")
    actions = np.stack(targets).astype(np.float32)
    if actions.shape[-1] != action_dim:
        raise ValueError(f"Action target dim mismatch: got {actions.shape[-1]}, expected {action_dim}")
    mean = torch.from_numpy(actions.mean(axis=0)).float()
    std = torch.from_numpy(actions.std(axis=0)).float().clamp_min(1e-6)
    return mean, std


def make_action_weights(action_columns: Sequence[str], hand_action_weight: float) -> torch.Tensor:
    weights = torch.ones(len(action_columns), dtype=torch.float32)
    for idx, name in enumerate(action_columns):
        if idx >= 3 or name in {"vel_roll", "vel_pinch", "vel_scoop", "vel_thumb_abduction"}:
            weights[idx] = float(hand_action_weight)
    return weights / weights.mean().clamp_min(1e-6)


def make_openvla_action_dim_weights(
    finger_weight: float,
    roll_weight: float = 1.0,
    scoop_weight: float = 0.0,
) -> torch.Tensor:
    """Weights for OpenVLA dims x,y,z,roll,pinch,scoop,thumb_abduction."""
    pinch_scoop_thumb = float(finger_weight)
    scoop = float(scoop_weight) if float(scoop_weight) > 0.0 else pinch_scoop_thumb
    raw = torch.tensor(
        [1.0, 1.0, 1.0, float(roll_weight), pinch_scoop_thumb, scoop, pinch_scoop_thumb],
        dtype=torch.float32,
    )
    if torch.any(raw <= 0):
        raise ValueError("OpenVLA action dim weights must be positive")
    return raw / raw.mean().clamp_min(1e-6)


def weighted_action_mse(pred_norm: torch.Tensor, target_norm: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    weighted = (pred_norm.float() - target_norm.float()).pow(2) * weights.view(1, -1)
    return weighted.sum(dim=-1).div(weights.sum().clamp_min(1.0)).mean()


def timestamp_tolerance(duration: float) -> float:
    return max(1e-4, abs(float(duration)) * 1e-6)


def _looks_like_local_timebase(values: np.ndarray, duration: float) -> bool:
    if values.size == 0:
        return True
    tolerance = timestamp_tolerance(duration)
    local_floor = -max(1.0, float(duration)) - tolerance
    return bool(values.min() >= local_floor and values.max() <= float(duration) + tolerance)


def local_relative_spike_timestamps(
    spike_timestamps: np.ndarray,
    start: float,
    end: float,
) -> np.ndarray:
    """Return spike timestamps in the episode-local timebase.

    Older built datasets already store local spike timestamps, while the source H5
    files store absolute timestamps. Keep this loader tolerant to either format.
    """
    raw = np.asarray(spike_timestamps, dtype=np.float64).reshape(-1)
    try:
        start_value = float(start)
        end_value = float(end)
    except (TypeError, ValueError):
        start_value = 0.0
        end_value = 0.0
    if not np.isfinite(start_value):
        start_value = 0.0
    if not np.isfinite(end_value):
        end_value = start_value

    duration = max(end_value - start_value, 0.0)
    finite = raw[np.isfinite(raw)]
    if finite.size > 0 and not _looks_like_local_timebase(finite, duration):
        raw = raw - start_value
    return raw.astype(np.float32, copy=False)


def action_stop_from_step_times(
    step_action_times: Optional[np.ndarray],
    duration: float,
) -> Optional[float]:
    if step_action_times is None:
        return None
    times = np.asarray(step_action_times, dtype=np.float64).reshape(-1)
    finite = times[np.isfinite(times)]
    if finite.size == 0:
        return None
    stop = float(finite.max())
    if not np.isfinite(stop):
        return None
    return max(0.0, min(stop, max(float(duration), 0.0)))


def normalize_spikes(
    spike_unit_index: np.ndarray,
    spike_timestamps: np.ndarray,
    unit_ids: Sequence[Any],
    start: float,
    end: float,
    unit_to_token: Dict[str, int],
    max_spikes: int,
    sequence_length: Optional[float],
    action_stop: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map dataset-built spike unit indices to model token ids."""
    units = np.asarray(spike_unit_index, dtype=np.int64).reshape(-1)
    timestamps = local_relative_spike_timestamps(spike_timestamps, start, end)
    n = min(units.size, timestamps.size)
    units = units[:n]
    timestamps = timestamps[:n]

    duration = max(float(end) - float(start), 0.0)
    keep = np.isfinite(timestamps)
    if action_stop is not None:
        stop = max(0.0, min(float(action_stop), duration))
        keep &= timestamps <= stop + timestamp_tolerance(duration)
    units = units[keep]
    timestamps = timestamps[keep]

    max_spike_count = int(max_spikes)
    if max_spike_count > 0 and units.size > max_spike_count:
        units = units[-max_spike_count:]
        timestamps = timestamps[-max_spike_count:]

    labels: List[str] = []
    for unit_index in units.tolist():
        if 0 <= int(unit_index) < len(unit_ids):
            labels.append(unit_label(unit_ids[int(unit_index)]))
        else:
            labels.append(f"unit_{int(unit_index)}")

    for label in labels:
        if label not in unit_to_token:
            unit_to_token[label] = len(unit_to_token) + 1
    token_ids = np.asarray([unit_to_token[label] for label in labels], dtype=np.int64)
    return token_ids, timestamps


def collect_unit_vocab(
    dataset_dirs: Sequence[str | Path],
    split: str,
    session_filter: Optional[str] = None,
) -> Dict[str, int]:
    labels: set[str] = set()
    for dataset_dir in dataset_dirs:
        for example in iter_examples(dataset_dir, split):
            metadata = example.get("episode_metadata", {})
            if session_filter:
                if not isinstance(metadata, Mapping) or not matches_session(metadata, session_filter):
                    continue
            neural = example.get("neural", {})
            if not isinstance(neural, Mapping):
                continue
            labels.update(unit_label(unit_id) for unit_id in neural.get("unit_ids", []))

    return {label: idx + 1 for idx, label in enumerate(sorted(labels))}


def ordered_unit_vocab(unit_to_token: Mapping[str, int]) -> List[str]:
    ordered = sorted(unit_to_token.items(), key=lambda item: int(item[1]))
    expected_indices = list(range(1, len(ordered) + 1))
    actual_indices = [int(index) for _, index in ordered]
    if actual_indices != expected_indices:
        raise ValueError("unit_to_token indices must be contiguous and start at 1")
    return [str(label) for label, _ in ordered]


def unit_ids_to_tokens(unit_ids: Sequence[Any], unit_to_token: Dict[str, int]) -> np.ndarray:
    token_ids: List[int] = []
    for unit_id in unit_ids:
        label = unit_label(unit_id)
        if label not in unit_to_token:
            unit_to_token[label] = len(unit_to_token) + 1
        token_ids.append(int(unit_to_token[label]))
    return np.asarray(token_ids, dtype=np.int64)


def add_start_end_unit_tokens(
    unit_tokens: np.ndarray,
    timestamps: np.ndarray,
    token_types: Optional[np.ndarray],
    input_mask: Optional[np.ndarray],
    unit_vocab_tokens: Optional[np.ndarray],
    sequence_length: float,
    timestamp_min: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    units = np.asarray(unit_tokens, dtype=np.int64).reshape(-1)
    times = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    n = min(units.size, times.size)
    units = units[:n]
    times = times[:n]

    if token_types is None:
        types = np.full(n, INPUT_TOKEN_TYPE_SPIKE, dtype=np.int64)
    else:
        types = np.asarray(token_types, dtype=np.int64).reshape(-1)[:n]
        if types.size < n:
            types = np.pad(types, (0, n - types.size), constant_values=INPUT_TOKEN_TYPE_SPIKE)
    if input_mask is None:
        mask = units > 0
    else:
        mask = np.asarray(input_mask, dtype=np.bool_).reshape(-1)[:n]
        if mask.size < n:
            mask = np.pad(mask, (0, n - mask.size), constant_values=False)

    unique_unit_tokens: List[int] = []
    seen: set[int] = set()
    if unit_vocab_tokens is not None:
        for token in np.asarray(unit_vocab_tokens, dtype=np.int64).reshape(-1).tolist():
            token = int(token)
            if token > 0 and token not in seen:
                unique_unit_tokens.append(token)
                seen.add(token)

    if not unique_unit_tokens:
        return units, times, types.astype(np.int64, copy=False), mask.astype(np.bool_, copy=False)

    boundary_units = np.asarray(unique_unit_tokens + unique_unit_tokens, dtype=np.int64)
    boundary_times = np.concatenate(
        [
            np.full(len(unique_unit_tokens), float(timestamp_min), dtype=np.float32),
            np.full(len(unique_unit_tokens), float(sequence_length), dtype=np.float32),
        ]
    )
    boundary_types = np.concatenate(
        [
            np.full(len(unique_unit_tokens), INPUT_TOKEN_TYPE_START, dtype=np.int64),
            np.full(len(unique_unit_tokens), INPUT_TOKEN_TYPE_END, dtype=np.int64),
        ]
    )
    boundary_mask = np.ones(boundary_units.size, dtype=np.bool_)

    return (
        np.concatenate([boundary_units, units]).astype(np.int64, copy=False),
        np.concatenate([boundary_times, times]).astype(np.float32, copy=False),
        np.concatenate([boundary_types, types]).astype(np.int64, copy=False),
        np.concatenate([boundary_mask, mask]).astype(np.bool_, copy=False),
    )


def load_spike_episodes(
    dataset_dir: str | Path,
    split: str,
    unit_to_token: Dict[str, int],
    max_spikes: int,
    sequence_length: float,
    limit: Optional[int],
    action_target_mode: str = "mean",
    action_dim: int = len(DEFAULT_ACTION_COLUMNS),
    session_filter: Optional[str] = None,
    clip_timestamps: bool = True,
    timestamp_min: Optional[float] = None,
    load_openvla_fields: bool = False,
    clip_to_action_stop: bool = True,
) -> List[SpikeEpisode]:
    episodes: List[SpikeEpisode] = []
    for example_idx, example in enumerate(iter_examples(dataset_dir, split)):
        metadata = example.get("episode_metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        if session_filter and not matches_session(metadata, session_filter):
            continue

        instruction = first_instruction(example).strip()
        neural = example.get("neural", {})
        if not instruction or not isinstance(neural, Mapping):
            continue

        neural_start = float(np.asarray(neural.get("start", 0.0)).item())
        neural_end = float(np.asarray(neural.get("end", sequence_length)).item())
        duration = max(neural_end - neural_start, 1e-6)
        step_actions = step_action_array(example)
        if step_actions is not None:
            if step_actions.shape[-1] < action_dim:
                raise ValueError(f"Action target has {step_actions.shape[-1]} dims, expected at least {action_dim}")
            step_actions = step_actions[:, :action_dim].astype(np.float32, copy=False)
            step_action_times = step_time_array(example, int(step_actions.shape[0]), duration, origin=neural_start)
            action_stop = action_stop_from_step_times(step_action_times, duration)
        else:
            step_action_times = None
            action_stop = None

        unit_vocab_tokens = unit_ids_to_tokens(neural.get("unit_ids", []), unit_to_token)
        unit_tokens, timestamps = normalize_spikes(
            neural["spike_unit_index"],
            neural["spike_timestamps"],
            neural.get("unit_ids", []),
            neural_start,
            neural_end,
            unit_to_token,
            max_spikes if clip_timestamps else 10**9,
            sequence_length if clip_timestamps else None,
            action_stop=action_stop if clip_to_action_stop else None,
        )
        token_types = np.full(unit_tokens.shape[0], INPUT_TOKEN_TYPE_SPIKE, dtype=np.int64)
        input_mask = (unit_tokens > 0).astype(np.bool_)
        if clip_timestamps:
            finite_timestamps = timestamps[np.isfinite(timestamps)]
            if timestamp_min is not None:
                boundary_timestamp_min = float(timestamp_min)
            elif finite_timestamps.size > 0:
                boundary_timestamp_min = min(0.0, float(finite_timestamps.min()))
            else:
                boundary_timestamp_min = 0.0
            unit_tokens, timestamps, token_types, input_mask = add_start_end_unit_tokens(
                unit_tokens,
                timestamps,
                token_types,
                input_mask,
                unit_vocab_tokens,
                float(sequence_length),
                timestamp_min=boundary_timestamp_min,
            )
        step_images: Optional[np.ndarray] = None
        step_proprio: Optional[np.ndarray] = None
        if load_openvla_fields:
            step_images, step_proprio = step_observation_arrays(example)
        session_file = session_name_from_metadata(metadata)
        episodes.append(
            SpikeEpisode(
                unit_tokens=unit_tokens,
                timestamps=timestamps,
                token_types=token_types,
                unit_vocab_tokens=unit_vocab_tokens,
                input_mask=input_mask,
                instruction=instruction,
                source=f"{Path(dataset_dir).name}:{example_idx}",
                target_action=select_action_target(step_actions, action_target_mode, action_dim),
                step_actions=step_actions,
                step_action_times=step_action_times,
                step_images=step_images,
                step_proprio=step_proprio,
                session_file=session_file,
                session_path=metadata_text(metadata, "session_path"),
                session_epoch_index=metadata_int(metadata, "session_epoch_index"),
                episode_index=metadata_int(metadata, "episode_index"),
                pair_index=metadata_int(metadata, "pair_index"),
                sample_stem=metadata_text(metadata, "sample_stem"),
                primary_task_tag=metadata_text(metadata, "primary_task_tag"),
                row_start=metadata_int(metadata, "row_start"),
                row_stop=metadata_int(metadata, "row_stop"),
            )
        )
        if limit is not None and len(episodes) >= limit:
            break
    return episodes




def expand_causal_action_windows(
    episodes: Sequence[SpikeEpisode],
    window_seconds: float,
    max_spikes: int,
    action_stride: int = 1,
    time_origin: str = "window_start",
    window_mode: str = "lookback",
    sequence_length: Optional[float] = None,
    chunk_seconds: float = 0.16,
) -> List[SpikeEpisode]:
    window_seconds = float(window_seconds)
    if window_seconds <= 0.0:
        raise ValueError("causal window length must be positive")
    if time_origin not in {"window_start", "action"}:
        raise ValueError("time_origin must be 'window_start' or 'action'")
    if window_mode not in CAUSAL_WINDOW_MODES:
        raise ValueError(f"window_mode must be one of {CAUSAL_WINDOW_MODES}")
    stride = max(1, int(action_stride))
    encode_sequence_length = float(sequence_length if sequence_length is not None else window_seconds)

    expanded: List[SpikeEpisode] = []
    for episode in episodes:
        if episode.step_actions is None or episode.step_action_times is None:
            continue
        units = np.asarray(episode.unit_tokens, dtype=np.int64).reshape(-1)
        timestamps = np.asarray(episode.timestamps, dtype=np.float32).reshape(-1)
        if units.size != timestamps.size:
            n = min(units.size, timestamps.size)
            units = units[:n]
            timestamps = timestamps[:n]
        if units.size > 0:
            first_unit = int(units[0])
            first_timestamp = float(timestamps[0])
        else:
            first_unit = 0
            first_timestamp = 0.0

        actions = np.asarray(episode.step_actions, dtype=np.float32)
        action_times = np.asarray(episode.step_action_times, dtype=np.float32).reshape(-1)
        count = min(actions.shape[0], action_times.shape[0])
        duration = float(action_times.max()) if action_times.size else window_seconds
        if timestamps.size:
            duration = max(duration, float(np.nanmax(timestamps)))
        for step_idx in range(0, count, stride):
            action_time = float(action_times[step_idx])
            bin_seconds = action_bin_seconds(action_times, step_idx, duration=duration)
            window_query_time = (
                step_idx * DEFAULT_ACTION_BIN_SECONDS if window_mode == "chunk_prefix" else action_time
            )
            window_start, window_end, origin, window_timestamp_min, window_timestamp_max = causal_window_spec(
                window_query_time,
                window_seconds=window_seconds,
                mode=window_mode,
                time_origin=time_origin,
                bin_seconds=bin_seconds,
                duration=duration,
                sequence_length=encode_sequence_length,
                chunk_seconds=chunk_seconds,
            )
            if window_mode == "chunk_prefix":
                in_window = (timestamps >= window_start) & (timestamps < window_end)
            else:
                in_window = (timestamps >= window_start) & (timestamps <= window_end + 1e-6)
            indices = np.flatnonzero(in_window)
            if indices.size > max_spikes:
                indices = indices[-int(max_spikes) :]

            if indices.size > 0:
                window_units = units[indices].astype(np.int64, copy=True)
                window_timestamps = (timestamps[indices] - origin).astype(np.float32, copy=False)
                window_timestamps = np.clip(
                    window_timestamps,
                    window_timestamp_min,
                    window_timestamp_max,
                ).astype(np.float32, copy=False)
                window_mask = np.ones(indices.size, dtype=np.bool_)
            else:
                window_units = np.asarray([first_unit], dtype=np.int64)
                pad_timestamp = np.clip(
                    first_timestamp - origin,
                    window_timestamp_min,
                    window_timestamp_max,
                )
                window_timestamps = np.asarray([pad_timestamp], dtype=np.float32)
                window_mask = np.zeros(1, dtype=np.bool_)

            window_token_types = np.full(window_units.shape[0], INPUT_TOKEN_TYPE_SPIKE, dtype=np.int64)
            window_units, window_timestamps, window_token_types, window_mask = add_start_end_unit_tokens(
                window_units,
                window_timestamps,
                window_token_types,
                window_mask,
                episode.unit_vocab_tokens,
                window_timestamp_max,
                timestamp_min=window_timestamp_min,
            )

            expanded.append(
                replace(
                    episode,
                    unit_tokens=window_units,
                    timestamps=window_timestamps,
                    token_types=window_token_types,
                    input_mask=window_mask,
                    target_action=actions[step_idx].astype(np.float32, copy=False),
                    source=f"{episode.source}:step_{step_idx:04d}",
                    action_time=action_time,
                    window_start=window_start,
                    window_end=window_end,
                    step_index=int(step_idx),
                )
            )

    return expanded


def expand_offline_teacher_forced_steps(
    episodes: Sequence[SpikeEpisode],
    action_stride: int = 1,
) -> List[SpikeEpisode]:
    """Expand each episode into per-step OpenVLA samples with shared full-trial spikes.

    Unlike causal windows, spike tokens are not sliced to [t-W, t]. Each sample keeps the
    episode neural sequence and only changes the visuo-motor target to step t.
    """
    stride = max(1, int(action_stride))
    expanded: List[SpikeEpisode] = []
    for episode in episodes:
        if episode.step_actions is None:
            continue
        actions = np.asarray(episode.step_actions, dtype=np.float32)
        # if actions.ndim == 1:
        #     actions = actions.reshape(1, -1)
        count = int(actions.shape[0])
        # if episode.step_images is not None:
        #     count = min(count, int(episode.step_images.shape[0]))
        # if episode.step_proprio is not None and episode.step_proprio.shape[0] > 0:
        #     count = min(count, int(episode.step_proprio.shape[0]))
        action_times = None
        if episode.step_action_times is not None:
            action_times = np.asarray(episode.step_action_times, dtype=np.float32).reshape(-1)
        #     if action_times.size > 0:
        #         count = min(count, int(action_times.size))
        # if count <= 0:
        #     continue
        for step_idx in range(0, count, stride):
            action_time = float(action_times[step_idx]) if action_times is not None else -1.0
            expanded.append(
                replace(
                    episode,
                    target_action=actions[step_idx].astype(np.float32, copy=False),
                    source=f"{episode.source}:step_{step_idx:04d}",
                    action_time=action_time,
                    window_start=float(episode.window_start),
                    window_end=float(episode.window_end),
                    step_index=int(step_idx),
                )
            )
    return expanded


def collate_spike_batch(batch: Sequence[Mapping[str, Any]], openvla_collator: Optional[Any] = None) -> Dict[str, Any]:
    batch_size = len(batch)
    max_len = max(1, max(int(item["unit_tokens"].numel()) for item in batch))
    unit_tokens = torch.zeros(batch_size, max_len, dtype=torch.long)
    timestamps = torch.zeros(batch_size, max_len, dtype=torch.float32)
    input_token_type = torch.zeros(batch_size, max_len, dtype=torch.long)
    input_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for row, item in enumerate(batch):
        n = int(item["unit_tokens"].numel())
        if n == 0:
            continue
        pad_unit = item["unit_tokens"][0].long()
        pad_timestamp = item["timestamps"][0].float()
        unit_tokens[row].fill_(int(pad_unit.item()))
        timestamps[row].fill_(float(pad_timestamp.item()))
        unit_tokens[row, :n] = item["unit_tokens"]
        timestamps[row, :n] = item["timestamps"]
        if "token_types" in item:
            input_token_type[row, :n] = item["token_types"].long()
        if "input_mask" in item:
            input_mask[row, :n] = item["input_mask"].bool()
        else:
            input_mask[row, :n] = True

    output = {
        "input_unit_index": unit_tokens,
        "input_timestamps": timestamps,
        "input_token_type": input_token_type,
        "input_mask": input_mask,
        "target_embeddings": torch.stack([item["target_embeddings"] for item in batch]),
        "target_mask": torch.stack([item["target_mask"] for item in batch]),
        "instruction_id": torch.stack([item["instruction_id"] for item in batch]),
        "instruction": [str(item.get("instruction", "")) for item in batch],
    }
    if "instruction_mask" in batch[0]:
        output["instruction_mask"] = torch.stack([item["instruction_mask"] for item in batch])
    if "replace_mask" in batch[0]:
        output["replace_mask"] = torch.stack([item["replace_mask"] for item in batch])
    if "target_action" in batch[0]:
        output["target_action"] = torch.stack([item["target_action"] for item in batch])
    if "openvla" in batch[0]:
        if openvla_collator is None:
            raise ValueError("openvla_collator is required when batch items contain OpenVLA samples")
        output["openvla"] = openvla_collator([item["openvla"] for item in batch])
    return output


class SpikeBatchCollator:
    def __init__(self, openvla_collator: Optional[Any] = None) -> None:
        self.openvla_collator = openvla_collator

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        return collate_spike_batch(batch, self.openvla_collator)


def build_openvla_action_training_context(
    args: argparse.Namespace,
    device: torch.device,
    action_dim: int,
) -> Optional[SimpleNamespace]:
    if args.openvla_action_weight <= 0.0:
        return None
    if int(args.openvla_action_num_images_in_input) != 1:
        raise NotImplementedError(
            "OpenVLA action loss currently supports the neural RLDS primary image only; "
            "set --openvla_action_num_images_in_input 1."
        )

    openvla_root = Path(args.openvla_oft_root).expanduser()
    if not openvla_root.exists():
        raise FileNotFoundError(f"OpenVLA-OFT root not found: {openvla_root}")
    openvla_root_str = str(openvla_root)
    if openvla_root_str not in sys.path:
        sys.path.insert(0, openvla_root_str)

    from experiments.robot import openvla_utils
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.models.projectors import ProprioProjector
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.constants import ACTION_DIM as OPENVLA_ACTION_DIM
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
    from prismatic.vla.datasets import RLDSBatchTransform

    if int(action_dim) != int(OPENVLA_ACTION_DIM):
        raise ValueError(f"OpenVLA ACTION_DIM={OPENVLA_ACTION_DIM}, but action columns define {action_dim} dims")

    openvla_utils.DEVICE = device
    cfg = SimpleNamespace(
        pretrained_checkpoint=str(Path(args.pretrained_checkpoint).expanduser()),
        load_in_8bit=False,
        load_in_4bit=False,
        use_film=bool(args.openvla_action_use_film),
        num_images_in_input=int(args.openvla_action_num_images_in_input),
        use_proprio=bool(args.openvla_action_use_proprio),
        use_l1_regression=True,
        use_diffusion=False,
        num_diffusion_steps_train=50,
        num_diffusion_steps_inference=50,
    )

    log_message(args, "Loading OpenVLA-OFT action path for neural action loss...")
    cwd = Path.cwd()
    try:
        os.chdir(openvla_root)
        vla = openvla_utils.get_vla(cfg)
        processor = openvla_utils.get_processor(cfg)
    finally:
        os.chdir(cwd)
    openvla_lora_config = apply_trainable_openvla_lora(vla, args)
    if openvla_lora_config:
        lora_trainable = sum(
            int(param.numel())
            for name, param in vla.language_model.named_parameters()
            if param.requires_grad and "lora_" in name
        )
        log_message(
            args,
            f"OpenVLA LoRA adapters installed: lora_trainable_params={lora_trainable} "
            f"config={openvla_lora_config}",
        )
    llm_dim = int(getattr(vla, "llm_dim", getattr(vla, "module", vla).llm_dim))

    def local_component_checkpoint_exists(component_name: str) -> bool:
        checkpoint_dir = Path(cfg.pretrained_checkpoint).expanduser()
        if not checkpoint_dir.is_dir():
            return True
        return bool(list(checkpoint_dir.glob(f"{component_name}--*.pt")))

    if bool(args.openvla_action_train_action_head) and not local_component_checkpoint_exists("action_head"):
        action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=OPENVLA_ACTION_DIM)
        action_head = action_head.to(torch.bfloat16).to(device)
        action_head.eval()
        log_message(args, "Initialized fresh OpenVLA action_head because no component checkpoint was found.")
    else:
        action_head = openvla_utils.get_action_head(cfg, llm_dim)

    if cfg.use_proprio:
        if bool(args.openvla_action_train_proprio_projector) and not local_component_checkpoint_exists(
            "proprio_projector"
        ):
            proprio_projector = ProprioProjector(llm_dim=llm_dim, proprio_dim=PROPRIO_DIM)
            proprio_projector = proprio_projector.to(torch.bfloat16).to(device)
            proprio_projector.eval()
            log_message(
                args,
                "Initialized fresh OpenVLA proprio_projector because no component checkpoint was found.",
            )
        else:
            proprio_projector = openvla_utils.get_proprio_projector(cfg, llm_dim, PROPRIO_DIM)
    else:
        proprio_projector = None

    action_tokenizer = ActionTokenizer(processor.tokenizer)
    batch_transform = RLDSBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder,
        use_wrist_image=False,
        use_proprio=cfg.use_proprio,
    )
    train_language_dropout = float(args.openvla_action_train_language_dropout)
    val_language_dropout = (
        train_language_dropout
        if args.openvla_action_val_language_dropout is None
        else float(args.openvla_action_val_language_dropout)
    )
    train_builder = OpenVLAActionBatchBuilder(
        batch_transform=batch_transform,
        dataset_name=args.openvla_action_dataset_name,
        use_proprio=cfg.use_proprio,
        prompt_mode=args.openvla_action_prompt_mode,
        neural_prompt_text=args.openvla_action_neural_prompt_text,
        language_dropout_prob=train_language_dropout,
        input_preprocessing=args.openvla_input_preprocessing,
        proprio_norm_stats=vla.norm_stats[args.openvla_action_dataset_name]["proprio"] if cfg.use_proprio else None,
    )
    val_builder = OpenVLAActionBatchBuilder(
        batch_transform=batch_transform,
        dataset_name=args.openvla_action_dataset_name,
        use_proprio=cfg.use_proprio,
        prompt_mode=args.openvla_action_prompt_mode,
        neural_prompt_text=args.openvla_action_neural_prompt_text,
        language_dropout_prob=val_language_dropout,
        input_preprocessing=args.openvla_input_preprocessing,
        proprio_norm_stats=vla.norm_stats[args.openvla_action_dataset_name]["proprio"] if cfg.use_proprio else None,
    )
    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length,
        processor.tokenizer.pad_token_id,
        padding_side="right",
    )
    loss_model = FrozenOpenVLAActionLoss(
        vla=vla,
        action_head=action_head,
        get_current_action_mask=get_current_action_mask,
        get_next_actions_mask=get_next_actions_mask,
        proprio_projector=proprio_projector,
        use_proprio=cfg.use_proprio,
        use_film=cfg.use_film,
        replace_language_embeddings=args.openvla_action_replace_language_embeddings,
        neural_blend_alpha=args.openvla_action_neural_blend_alpha,
        loss_type=args.openvla_action_loss_type,
        loss_std_floor=args.openvla_action_loss_std_floor,
        train_vla_lora=bool(args.openvla_lora_enable),
        openvla_lora_config=openvla_lora_config,
        train_action_head=bool(args.openvla_action_train_action_head),
        train_proprio_projector=bool(args.openvla_action_train_proprio_projector),
        conditioning_mode=args.openvla_action_conditioning_mode,
        neural_token_mask_mode=args.openvla_action_neural_token_mask_mode,
        action_unnorm_key=args.openvla_action_dataset_name,
        action_dim_weights=make_openvla_action_dim_weights(
            finger_weight=args.openvla_hand_action_weight,
            roll_weight=args.openvla_roll_action_weight,
            scoop_weight=args.openvla_scoop_action_weight,
        ),
        finger_gate_weight=args.openvla_finger_gate_weight,
        release_finger_weight=args.openvla_release_finger_weight,
        release_open_weight=args.openvla_release_open_weight,
        grasp_close_weight=args.openvla_grasp_close_weight,
        grasp_close_scope=args.openvla_grasp_close_scope,
        orient_roll_weight=args.openvla_orient_roll_weight,
        orient_finger_scale=args.openvla_orient_finger_scale,
    )
    loss_model.eval()

    return SimpleNamespace(
        builder=train_builder,
        train_builder=train_builder,
        val_builder=val_builder,
        collator=collator,
        loss_model=loss_model,
        chunk_size=int(NUM_ACTIONS_CHUNK),
        action_dim=int(OPENVLA_ACTION_DIM),
        proprio_dim=int(PROPRIO_DIM),
        cfg=cfg,
        openvla_lora_config=openvla_lora_config,
    )


def make_target_bank(language_cache: Any, language_alignment_target: str = "full_prompt") -> Tuple[torch.Tensor, torch.Tensor]:
    ordered = sorted(language_cache.instruction_to_id.items(), key=lambda item: item[1])
    embeddings = torch.stack([language_cache.embeddings[instruction] for instruction, _ in ordered])
    if language_alignment_target == "instruction":
        masks = torch.stack([language_cache.instruction_masks[instruction] for instruction, _ in ordered])
    elif language_alignment_target == "full_prompt":
        masks = torch.stack([language_cache.masks[instruction] for instruction, _ in ordered])
    else:
        raise ValueError(f"Unsupported language_alignment_target: {language_alignment_target}")
    return embeddings, masks


def summarize_tensor(name: str, value: torch.Tensor) -> None:
    tensor = value.detach()
    shape = tuple(tensor.shape)
    dtype = str(tensor.dtype).replace("torch.", "")
    device = str(tensor.device)
    if tensor.numel() == 0:
        print(f"  {name}: shape={shape} dtype={dtype} device={device} empty")
        return

    if tensor.dtype == torch.bool:
        true_count = int(tensor.sum().item())
        print(f"  {name}: shape={shape} dtype={dtype} device={device} true={true_count}/{tensor.numel()}")
        return

    if not torch.is_floating_point(tensor):
        tensor_float = tensor.float()
    else:
        tensor_float = tensor.float()
    finite = torch.isfinite(tensor_float)
    finite_count = int(finite.sum().item())
    if finite_count == 0:
        print(f"  {name}: shape={shape} dtype={dtype} device={device} finite=0/{tensor.numel()}")
        return

    values = tensor_float[finite]
    print(
        f"  {name}: shape={shape} dtype={dtype} device={device} "
        f"min={values.min().item():.6g} max={values.max().item():.6g} "
        f"mean={values.mean().item():.6g} std={values.std(unbiased=False).item():.6g} "
        f"finite={finite_count}/{tensor.numel()}"
    )


def summarize_episode(prefix: str, episode: SpikeEpisode) -> None:
    spike_count = int(episode.unit_tokens.shape[0])
    if episode.input_mask is not None:
        real_mask = np.asarray(episode.input_mask, dtype=np.bool_).reshape(-1)[:spike_count]
    else:
        real_mask = np.ones(spike_count, dtype=np.bool_)
    real_count = int(real_mask.sum())
    real_units = episode.unit_tokens[:spike_count][real_mask] if spike_count > 0 else np.asarray([], dtype=np.int64)
    real_timestamps = episode.timestamps[:spike_count][real_mask] if spike_count > 0 else np.asarray([], dtype=np.float32)
    unique_units = int(np.unique(real_units).shape[0]) if real_units.size > 0 else 0
    if real_timestamps.size > 0:
        time_range = f"{float(real_timestamps.min()):.4f}..{float(real_timestamps.max()):.4f}"
    elif episode.timestamps.size > 0:
        time_range = f"padded@{float(episode.timestamps[0]):.4f}"
    else:
        time_range = "empty"
    window_text = ""
    if episode.step_index >= 0:
        window_text = (
            f" step={episode.step_index} action_t={episode.action_time:.4f} "
            f"window={episode.window_start:.4f}..{episode.window_end:.4f}"
        )
    print(
        f"  {prefix}: sample={episode.sample_stem or episode.source} "
        f"task={episode.primary_task_tag or episode.instruction!r} "
        f"session_epoch={episode.session_epoch_index} rows={episode.row_start}:{episode.row_stop} "
        f"spikes={spike_count} real={real_count}/{spike_count} unique_units={unique_units} t={time_range}"
        f"{window_text}"
    )
    if episode.target_action is not None:
        action = np.asarray(episode.target_action, dtype=np.float32)
        print(
            f"    target_action shape={action.shape} "
            f"min={float(action.min()):.6g} max={float(action.max()):.6g} mean={float(action.mean()):.6g}"
        )
    print(f"    instruction={episode.instruction!r}")


def summarize_episode_list(name: str, episodes: Sequence[SpikeEpisode], limit: int) -> None:
    print(f"[{name}] episodes={len(episodes)} sessions={episode_session_counts(episodes)}")
    for idx, episode in enumerate(list(episodes)[: max(0, limit)]):
        summarize_episode(f"{name}[{idx}]", episode)


def summarize_batch(batch: Mapping[str, torch.Tensor]) -> None:
    print("[batch]")
    for key, value in batch.items():
        if torch.is_tensor(value):
            summarize_tensor(key, value)
        else:
            print(f"  {key}: {type(value).__name__}")


def summarize_gradients(parameters: Sequence[torch.nn.Parameter]) -> None:
    total_sq = 0.0
    max_norm = 0.0
    max_name = ""
    counted = 0
    for idx, parameter in enumerate(parameters):
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().float()
        norm = float(grad.norm().item())
        total_sq += norm * norm
        counted += 1
        if norm > max_norm:
            max_norm = norm
            max_name = f"param_{idx}"
    print(
        f"[gradients] tensors_with_grad={counted} "
        f"global_norm={math.sqrt(total_sq):.6g} max_norm={max_norm:.6g} max={max_name}"
    )


def run_training_debug_probe(
    args: argparse.Namespace,
    model: SpikeNeuralLanguageBridge,
    action_probe: Optional[EmbeddingActionProbe],
    train_episodes: Sequence[SpikeEpisode],
    val_episodes: Sequence[SpikeEpisode],
    train_loader: DataLoader,
    target_bank: torch.Tensor,
    target_bank_mask: torch.Tensor,
    device: torch.device,
    action_mean: Optional[torch.Tensor],
    action_std: Optional[torch.Tensor],
    action_weights: Optional[torch.Tensor],
    openvla_action_loss_model: Optional[FrozenOpenVLAActionLoss],
    optimizer: torch.optim.Optimizer,
    optimizer_params: Sequence[torch.nn.Parameter],
) -> None:
    print("========== TRAINING DEBUG PROBE ==========")
    print(f"device={device} batch_size={args.batch_size} action_weight={args.action_weight}")
    print(f"model_dim={model.config.model_dim} num_latents={model.config.num_latents} llm_dim={model.config.llm_dim}")
    summarize_episode_list("train", train_episodes, args.debug_episode_limit)
    summarize_episode_list("val", val_episodes, args.debug_episode_limit)
    print("[target_bank]")
    summarize_tensor("target_bank", target_bank)
    summarize_tensor("target_bank_mask", target_bank_mask)
    if action_mean is not None and action_std is not None and action_weights is not None:
        print("[action_normalization]")
        summarize_tensor("action_mean", action_mean)
        summarize_tensor("action_std", action_std)
        summarize_tensor("action_weights", action_weights)

    batch = next(iter(train_loader))
    summarize_batch(batch)

    if args.debug_breakpoint:
        print("[debug] entering pdb before compute_losses(...)")
        breakpoint()

    if args.freeze_neural_bridge:
        model.eval()
    else:
        model.train()
    if action_probe is not None:
        action_probe.train()
    if openvla_action_loss_model is not None:
        openvla_action_loss_model.train()
    target_bank = target_bank.to(device)
    target_bank_mask = target_bank_mask.to(device)
    target_pool = torch.nn.functional.normalize(masked_mean(target_bank, target_bank_mask), dim=-1).detach()
    optimizer.zero_grad(set_to_none=True)
    pred, metrics, openvla_pred, openvla_target = compute_losses(
        model,
        action_probe,
        batch,
        device,
        args.contrastive_weight,
        args.retrieval_ce_weight,
        args.retrieval_ce_label_smoothing,
        args.retrieval_ce_logit_scale,
        args.alignment_gap_weight,
        args.alignment_gap_margin,
        target_pool,
        args.pooled_cosine_weight,
        args.pooled_mp_contrastive_weight,
        args.pooled_mp_contrastive_logit_scale,
        args.token_cosine_weight,
        args.token_mse_weight,
        args.token_norm_weight,
        args.action_weight,
        action_mean,
        action_std,
        action_weights,
        openvla_action_loss_model,
        args.openvla_action_weight,
    )
    print("[forward]")
    summarize_tensor("pred", pred)
    print("[losses]")
    for name, value in metrics.items():
        print(f"  {name}: {float(value.detach().cpu()):.6g}")
    if openvla_pred is not None and openvla_target is not None:
        print("[openvla_r2] batch-level (not epoch-pooled)")
        for name, value in openvla_pooled_r2_metrics([openvla_pred], [openvla_target]).items():
            print(f"  {name}: {value:.6g}")

    metrics["loss"].backward()
    summarize_gradients(optimizer_params)
    if args.debug_optimizer_step:
        optimizer.step()
        print("[optimizer] optimizer.step() completed")
    else:
        print("[optimizer] skipped optimizer.step(); pass --debug_optimizer_step to run it")
    print("========== END TRAINING DEBUG PROBE ==========")


def openvla_pooled_r2_metrics(
    pred_chunks: Sequence[torch.Tensor],
    target_chunks: Sequence[torch.Tensor],
) -> Dict[str, float]:
    """One TorchMetrics R² per action dim after stacking all queries and chunk steps.

    Expects unnormalized predictions and raw GT, both shaped (N, chunk_size, 7)
    before flattening to (N * chunk_size, 7). Equivalent to
    ``R2Score(multioutput="raw_values")`` / sklearn ``r2_score(..., multioutput="raw_values")``.
    Not a mean of per-query R²s, and not flattened across dimensions.
    """
    from torchmetrics.functional.regression import r2_score as torchmetrics_r2_score

    if not pred_chunks or not target_chunks:
        return {}
    pred = torch.cat([chunk.detach().cpu().float() for chunk in pred_chunks], dim=0)
    target = torch.cat([chunk.detach().cpu().float() for chunk in target_chunks], dim=0)
    if pred.shape != target.shape:
        raise ValueError(f"OpenVLA R2 shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if pred.ndim == 2:
        pred = pred.unsqueeze(1)
        target = target.unsqueeze(1)
    if pred.ndim != 3:
        raise ValueError(f"OpenVLA R2 expects (N, T, D) action chunks, got {tuple(pred.shape)}")

    metrics: Dict[str, float] = {
        "openvla_action_r2_num_chunks": float(pred.shape[0]),
        "openvla_action_r2_chunk_size": float(pred.shape[1]),
    }
    y_pred = pred.reshape(-1, pred.shape[-1])
    y_true = target.reshape(-1, target.shape[-1])
    if int(y_pred.shape[0]) < 2:
        return metrics
    scores = torchmetrics_r2_score(y_pred, y_true, multioutput="raw_values").detach().cpu().float().view(-1)
    dim_scores: List[float] = []
    for dim, score in enumerate(scores.tolist()):
        if not math.isfinite(score):
            continue
        metrics[f"openvla_action_r2_dim_{dim}"] = float(score)
        dim_scores.append(float(score))
    if dim_scores:
        metrics["openvla_action_r2_dim_mean"] = float(sum(dim_scores) / len(dim_scores))
    return metrics


def openvla_per_dim_r2_values(metrics: Mapping[str, float]) -> List[float]:
    values: List[float] = []
    dim = 0
    while True:
        key = f"openvla_action_r2_dim_{dim}"
        if key not in metrics:
            break
        values.append(float(metrics[key]))
        dim += 1
    return values


def compute_losses(
    model: SpikeNeuralLanguageBridge,
    action_probe: Optional[EmbeddingActionProbe],
    batch: Mapping[str, Any],
    device: torch.device,
    contrastive_weight: float,
    retrieval_ce_weight: float,
    retrieval_ce_label_smoothing: float,
    retrieval_ce_logit_scale: float,
    alignment_gap_weight: float,
    alignment_gap_margin: float,
    retrieval_target_pool: Optional[torch.Tensor],
    pooled_cosine_weight: float,
    pooled_mp_contrastive_weight: float,
    pooled_mp_contrastive_logit_scale: float,
    token_cosine_weight: float,
    token_mse_weight: float,
    token_norm_weight: float,
    action_weight: float,
    action_mean: Optional[torch.Tensor],
    action_std: Optional[torch.Tensor],
    action_weights: Optional[torch.Tensor],
    openvla_action_loss_model: Optional[FrozenOpenVLAActionLoss] = None,
    openvla_action_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    pred = model(
        input_unit_index=batch["input_unit_index"].to(device, non_blocking=True),
        input_timestamps=batch["input_timestamps"].to(device, non_blocking=True),
        input_mask=batch["input_mask"].to(device, non_blocking=True),
        input_token_type=batch["input_token_type"].to(device, non_blocking=True),
    )
    target = batch["target_embeddings"].to(device, non_blocking=True)
    mask = batch["target_mask"].to(device, non_blocking=True)
    instruction_id = batch["instruction_id"].to(device, non_blocking=True)

    if pred.shape[1] != target.shape[1]:
        raise ValueError(f"Predicted {pred.shape[1]} latent tokens but target has {target.shape[1]} tokens")

    # Build disabled objectives out of the graph entirely. Besides avoiding
    # unnecessary work, this prevents a disabled term from contaminating an
    # action-only run through ``0 * NaN``.
    loss = pred.sum() * 0.0
    metrics: Dict[str, torch.Tensor] = {
        "loss": loss,
        "alignment_tokens": mask.float().sum(dim=1).mean(),
    }
    if contrastive_weight != 0.0:
        contrastive = multi_positive_contrastive_loss(pred, target, mask, instruction_id, model.logit_scale.exp())
        loss = loss + float(contrastive_weight) * contrastive
        metrics["loss"] = loss
        metrics["contrastive_loss"] = contrastive
    if token_cosine_weight != 0.0:
        token_cosine = masked_cosine_loss(pred, target, mask)
        loss = loss + float(token_cosine_weight) * token_cosine
        metrics["loss"] = loss
        metrics["token_cosine_loss"] = token_cosine
    if token_mse_weight != 0.0:
        token_mse = masked_mse_loss(pred, target, mask)
        loss = loss + float(token_mse_weight) * token_mse
        metrics["loss"] = loss
        metrics["token_mse_loss"] = token_mse
    if token_norm_weight != 0.0:
        token_norm = masked_norm_loss(pred, target, mask)
        loss = loss + float(token_norm_weight) * token_norm
        metrics["loss"] = loss
        metrics["token_norm_loss"] = token_norm

    pred_pool_raw: Optional[torch.Tensor] = None
    pred_pool_for_alignment: Optional[torch.Tensor] = None
    target_pool_positive: Optional[torch.Tensor] = None
    needs_retrieval_loss = retrieval_ce_weight != 0.0 or alignment_gap_weight != 0.0
    needs_pred_pool = (
        pooled_cosine_weight != 0.0
        or pooled_mp_contrastive_weight != 0.0
        or (retrieval_target_pool is not None and needs_retrieval_loss)
    )
    if needs_pred_pool:
        pred_pool_raw = masked_mean(pred, mask)
    if pooled_cosine_weight > 0.0 or pooled_mp_contrastive_weight > 0.0:
        if pred_pool_raw is None:
            pred_pool_raw = masked_mean(pred, mask)
        target_pool_raw = masked_mean(target, mask)
        pred_pool_for_alignment, target_pool_positive = model.project_pooled_for_alignment(
            pred_pool_raw,
            target_pool_raw,
        )
        if model.uses_pooled_alignment_projection():
            metrics["pooled_alignment_dim"] = pred_pool_for_alignment.new_tensor(
                float(pred_pool_for_alignment.shape[-1])
            )
    if pooled_cosine_weight > 0.0:
        if pred_pool_for_alignment is None or target_pool_positive is None:
            raise RuntimeError("pooled cosine loss requires pooled neural and target embeddings")
        pooled_cosine = 1.0 - torch.nn.functional.cosine_similarity(
            pred_pool_for_alignment.float(),
            target_pool_positive.float(),
            dim=-1,
        ).mean()
        loss = loss + float(pooled_cosine_weight) * pooled_cosine
        metrics["loss"] = loss
        metrics["pooled_cosine_loss"] = pooled_cosine

    if pooled_mp_contrastive_weight > 0.0:
        if pred_pool_for_alignment is None or target_pool_positive is None:
            raise RuntimeError("pooled multi-positive contrastive loss requires pooled neural and target embeddings")
        if pooled_mp_contrastive_logit_scale > 0.0:
            pooled_mp_scale = pred_pool_for_alignment.new_tensor(float(pooled_mp_contrastive_logit_scale))
        else:
            pooled_mp_scale = model.logit_scale.exp()
        pooled_mp_contrastive, pooled_mp_metrics = symmetric_multi_positive_pooled_contrastive_loss(
            pred_pool_for_alignment,
            target_pool_positive,
            instruction_id.long(),
            pooled_mp_scale,
        )
        loss = loss + float(pooled_mp_contrastive_weight) * pooled_mp_contrastive
        metrics["loss"] = loss
        metrics.update(pooled_mp_metrics)

    if retrieval_target_pool is not None and needs_retrieval_loss:
        if pred_pool_raw is None:
            pred_pool_raw = masked_mean(pred, mask)
        pred_pool = torch.nn.functional.normalize(pred_pool_raw, dim=-1)
        similarity = pred_pool.float() @ retrieval_target_pool.float().t()
        if retrieval_ce_logit_scale > 0.0:
            retrieval_scale = pred_pool.new_tensor(float(retrieval_ce_logit_scale))
        else:
            retrieval_scale = model.logit_scale.exp().float()
        retrieval_logits = retrieval_scale.clamp(max=100.0) * similarity
        retrieval_ce = torch.nn.functional.cross_entropy(
            retrieval_logits,
            instruction_id.long(),
            label_smoothing=float(retrieval_ce_label_smoothing),
        )
        if retrieval_ce_weight > 0.0:
            loss = loss + float(retrieval_ce_weight) * retrieval_ce
            metrics["loss"] = loss
        metrics["retrieval_ce_loss"] = retrieval_ce
        metrics["retrieval_logit_scale"] = retrieval_scale.detach()

        positive_similarity = similarity.gather(1, instruction_id.long().view(-1, 1)).squeeze(1)
        negative_mask = ~torch.nn.functional.one_hot(
            instruction_id.long(),
            num_classes=similarity.shape[1],
        ).bool()
        negative_count = negative_mask.sum(dim=1).clamp_min(1)
        negative_similarity_mean = similarity.masked_fill(~negative_mask, 0.0).sum(dim=1) / negative_count
        negative_similarity_hard = similarity.masked_fill(~negative_mask, torch.finfo(similarity.dtype).min).max(dim=1).values
        alignment_gap_mean = positive_similarity - negative_similarity_mean
        alignment_gap_hard = positive_similarity - negative_similarity_hard
        alignment_gap_loss = torch.nn.functional.relu(
            pred_pool.new_tensor(float(alignment_gap_margin)) - alignment_gap_hard
        ).mean()
        if alignment_gap_weight > 0.0:
            loss = loss + float(alignment_gap_weight) * alignment_gap_loss
            metrics["loss"] = loss
        metrics["alignment_pos_sim"] = positive_similarity.mean()
        metrics["alignment_neg_sim_mean"] = negative_similarity_mean.mean()
        metrics["alignment_neg_sim_hard"] = negative_similarity_hard.mean()
        metrics["alignment_gap_mean"] = alignment_gap_mean.mean()
        metrics["alignment_gap_hard"] = alignment_gap_hard.mean()
        metrics["alignment_gap_loss"] = alignment_gap_loss

    if action_probe is not None and action_weight > 0.0:
        if "target_action" not in batch:
            raise KeyError("Batch does not contain target_action; set --action_weight 0 or use neural RLDS with steps/action")
        if action_mean is None or action_std is None or action_weights is None:
            raise ValueError("Action-aware training requires action_mean, action_std, and action_weights")

        target_action = batch["target_action"].to(device, non_blocking=True)
        target_action_norm = (target_action - action_mean) / action_std
        pred_action_norm = action_probe(pred, mask)
        action_loss = weighted_action_mse(pred_action_norm, target_action_norm, action_weights)
        loss = loss + action_weight * action_loss
        metrics["loss"] = loss
        metrics["action_loss"] = action_loss

        pred_action = pred_action_norm * action_std + action_mean
        residual = pred_action - target_action
        metrics["action_mae"] = residual.abs().mean()
        metrics["action_rmse"] = residual.pow(2).mean().sqrt()
        if residual.shape[-1] > 3:
            metrics["hand_action_mae"] = residual[:, 3:].abs().mean()
            metrics["hand_action_rmse"] = residual[:, 3:].pow(2).mean().sqrt()

    openvla_pred: Optional[torch.Tensor] = None
    openvla_target: Optional[torch.Tensor] = None
    if openvla_action_loss_model is not None and openvla_action_weight > 0.0:
        if "openvla" not in batch:
            raise KeyError("Batch does not contain OpenVLA action fields; OpenVLA action loss cannot run")
        replace_mask = batch.get("replace_mask", batch["target_mask"]).to(device, non_blocking=True)
        metrics["replace_tokens"] = replace_mask.float().sum(dim=1).mean()
        openvla_action_loss, openvla_metrics, openvla_pred, openvla_target = openvla_action_loss_model(
            pred,
            mask,
            batch["openvla"],
            replace_mask=replace_mask,
            return_predictions=True,
            instructions=batch.get("instruction"),
        )
        loss = loss + float(openvla_action_weight) * openvla_action_loss
        metrics["loss"] = loss
        metrics.update(openvla_metrics)

    return pred, metrics, openvla_pred, openvla_target


@torch.inference_mode()
def evaluate(
    model: SpikeNeuralLanguageBridge,
    action_probe: Optional[EmbeddingActionProbe],
    dataloader: DataLoader,
    target_bank: torch.Tensor,
    target_bank_mask: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    action_mean: Optional[torch.Tensor],
    action_std: Optional[torch.Tensor],
    action_weights: Optional[torch.Tensor],
    openvla_action_loss_model: Optional[FrozenOpenVLAActionLoss],
) -> Dict[str, float]:
    model.eval()
    if action_probe is not None:
        action_probe.eval()
    if openvla_action_loss_model is not None:
        openvla_action_loss_model.eval()
    target_bank = target_bank.to(device)
    target_bank_mask = target_bank_mask.to(device)
    target_pool_raw = masked_mean(target_bank, target_bank_mask)
    target_pool = torch.nn.functional.normalize(target_pool_raw, dim=-1).detach()
    target_pool_projected: Optional[torch.Tensor] = None
    if model.uses_pooled_alignment_projection():
        target_pool_projected = torch.nn.functional.normalize(
            model.text_pool_projector(target_pool_raw.float()),
            dim=-1,
        ).detach()
    metric_sums: Dict[str, float] = {}
    total_count = 0
    total_correct_raw = 0
    total_correct_projected = 0
    openvla_pred_chunks: List[torch.Tensor] = []
    openvla_target_chunks: List[torch.Tensor] = []

    for batch in dataloader:
        pred, metrics, openvla_pred, openvla_target = compute_losses(
            model,
            action_probe,
            batch,
            device,
            args.contrastive_weight,
            args.retrieval_ce_weight,
            args.retrieval_ce_label_smoothing,
            args.retrieval_ce_logit_scale,
            args.alignment_gap_weight,
            args.alignment_gap_margin,
            target_pool,
            args.pooled_cosine_weight,
            args.pooled_mp_contrastive_weight,
            args.pooled_mp_contrastive_logit_scale,
            args.token_cosine_weight,
            args.token_mse_weight,
            args.token_norm_weight,
            args.action_weight,
            action_mean,
            action_std,
            action_weights,
            openvla_action_loss_model,
            args.openvla_action_weight,
        )
        mask = batch["target_mask"].to(device, non_blocking=True)
        instruction_id = batch["instruction_id"].to(device, non_blocking=True)
        batch_size = int(instruction_id.numel())
        pred_pool_raw = masked_mean(pred, mask)
        pred_pool = torch.nn.functional.normalize(pred_pool_raw, dim=-1)
        predicted_id = (pred_pool.float() @ target_pool.float().t()).argmax(dim=1)

        total_correct_raw += int(predicted_id.eq(instruction_id).sum().item())
        if target_pool_projected is not None:
            pred_pool_projected = torch.nn.functional.normalize(
                model.neural_pool_projector(pred_pool_raw.float()),
                dim=-1,
            )
            predicted_projected_id = (
                pred_pool_projected.float() @ target_pool_projected.float().t()
            ).argmax(dim=1)
            total_correct_projected += int(predicted_projected_id.eq(instruction_id).sum().item())
        total_count += batch_size
        for name, value in metrics.items():
            metric_sums[name] = metric_sums.get(name, 0.0) + float(value.item()) * batch_size
        if openvla_pred is not None and openvla_target is not None:
            openvla_pred_chunks.append(openvla_pred.detach().cpu())
            openvla_target_chunks.append(openvla_target.detach().cpu())

    denom = max(total_count, 1)
    out = {name: value / denom for name, value in metric_sums.items()}
    out.update(openvla_pooled_r2_metrics(openvla_pred_chunks, openvla_target_chunks))
    out["retrieval_top1_raw"] = total_correct_raw / denom
    if target_pool_projected is not None:
        out["retrieval_top1_projected"] = total_correct_projected / denom
        out["retrieval_top1"] = out["retrieval_top1_projected"]
    else:
        out["retrieval_top1"] = out["retrieval_top1_raw"]
    return out


def write_metrics(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(payload) + "\n")


def log_message(args: argparse.Namespace, *values: Any, **kwargs: Any) -> None:
    if not bool(getattr(args, "quiet", False)):
        print(*values, **kwargs)


def flatten_scalar_metrics(payload: Mapping[str, Any], prefix: str = "") -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_scalar_metrics(value, name))
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


def init_wandb_run(args: argparse.Namespace, out_dir: Path, metadata: Mapping[str, Any]) -> Optional[Any]:
    if not args.wandb_project or args.wandb_mode == "disabled":
        return None
    if args.quiet:
        os.environ.setdefault("WANDB_SILENT", "true")
        os.environ.setdefault("WANDB_CONSOLE", "off")
    try:
        import wandb
    except ImportError as exc:
        raise ImportError("Install wandb or leave --wandb_project empty to disable W&B logging") from exc

    tags = [tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()]
    config = dict(vars(args))
    config.update(
        {
            "train_rows": metadata.get("train_rows"),
            "val_rows": metadata.get("val_rows"),
            "uses_action_probe": metadata.get("uses_action_probe"),
            "uses_openvla_action_loss": metadata.get("uses_openvla_action_loss"),
            "openvla_action_chunk_size": metadata.get("openvla_action_chunk_size"),
            "openvla_action_dim": metadata.get("openvla_action_dim"),
            "openvla_proprio_dim": metadata.get("openvla_proprio_dim"),
        }
    )
    init_kwargs: Dict[str, Any] = {
        "project": args.wandb_project,
        "mode": args.wandb_mode,
        "config": config,
        "dir": str(out_dir),
    }
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    if args.wandb_run_name:
        init_kwargs["name"] = args.wandb_run_name
    if args.wandb_group:
        init_kwargs["group"] = args.wandb_group
    if tags:
        init_kwargs["tags"] = tags
    run = wandb.init(**init_kwargs)
    run.define_metric("global_step")
    run.define_metric("*", step_metric="global_step")
    return run


def log_wandb_batch_metrics(
    wandb_run: Optional[Any],
    metrics: Mapping[str, torch.Tensor],
    epoch: int,
    step_in_epoch: int,
    global_step: int,
) -> None:
    if wandb_run is None:
        return
    payload = {
        f"train_batch/{name}": float(value.detach().cpu().item())
        for name, value in metrics.items()
    }
    payload["epoch"] = float(epoch)
    payload["step_in_epoch"] = float(step_in_epoch)
    payload["global_step"] = float(global_step)
    wandb_run.log(payload)


def log_wandb_epoch_metrics(wandb_run: Optional[Any], payload: Mapping[str, Any], global_step: int) -> None:
    if wandb_run is None:
        return
    epoch = int(payload["epoch"])
    metrics = flatten_scalar_metrics(payload)
    metrics["epoch"] = float(epoch)
    metrics["global_step"] = float(global_step)
    wandb_run.log(metrics)


def run_closed_loop_validation(
    args: argparse.Namespace,
    checkpoint_path: Path,
    out_dir: Path,
    epoch: int,
) -> Dict[str, Any]:
    script = Path(args.closed_loop_val_script).expanduser()
    python = Path(args.closed_loop_val_python).expanduser()
    if not script.exists():
        raise FileNotFoundError(f"Closed-loop validation script not found: {script}")
    if not python.exists():
        raise FileNotFoundError(f"Closed-loop validation Python not found: {python}")

    data_root = Path(args.closed_loop_val_data_root_dir).expanduser()
    neural_dataset_dir = args.closed_loop_val_neural_dataset_dir or args.val_dataset_dir
    val_out_dir = out_dir / "closed_loop_val" / f"epoch_{epoch:04d}"
    cmd = [
        str(python),
        str(script),
        "--pretrained_checkpoint",
        str(Path(args.pretrained_checkpoint).expanduser()),
        "--data_root_dir",
        str(data_root),
        "--dataset_name",
        args.closed_loop_val_dataset_name,
        "--unnorm_key",
        args.closed_loop_val_unnorm_key,
        "--out_dir",
        str(val_out_dir),
        "--policy_mode",
        "model",
        "--query_every",
        str(args.closed_loop_val_query_every),
        "--input_preprocessing",
        args.openvla_input_preprocessing,
        "--write_videos",
        str(bool(args.closed_loop_val_write_videos)).lower(),
        "--gl_backend",
        args.closed_loop_val_gl_backend,
        "--camera",
        args.closed_loop_val_camera,
        "--width",
        str(args.closed_loop_val_width),
        "--height",
        str(args.closed_loop_val_height),
        "--fps",
        str(args.closed_loop_val_fps),
        "--input_hz",
        str(args.closed_loop_val_fps),
        "--integration_scale",
        str(args.closed_loop_val_integration_scale),
        "--action_ema",
        str(args.closed_loop_val_action_ema),
        "--neural_language_checkpoint",
        str(checkpoint_path),
        "--neural_provider_type",
        "spike",
        "--neural_data_path",
        str(Path(neural_dataset_dir).expanduser()),
        "--neural_device",
        args.closed_loop_val_neural_device or args.device,
        "--neural_language_blend_alpha",
        str(
            args.openvla_action_neural_blend_alpha
            if args.closed_loop_val_neural_blend_alpha is None
            else args.closed_loop_val_neural_blend_alpha
        ),
    ]

    optional_paths = (
        ("--scene", args.closed_loop_val_scene),
        ("--render_utils_dir", args.closed_loop_val_render_utils_dir),
    )
    for flag, value in optional_paths:
        if value:
            cmd.extend([flag, str(Path(value).expanduser())])
    if args.closed_loop_val_max_episodes is not None:
        cmd.extend(["--max_episodes", str(args.closed_loop_val_max_episodes)])
    if args.closed_loop_val_max_frames_per_episode is not None:
        cmd.extend(["--max_frames_per_episode", str(args.closed_loop_val_max_frames_per_episode)])
    if args.closed_loop_val_sample_stems:
        cmd.extend(["--sample_stems", args.closed_loop_val_sample_stems])

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(BUNDLE_ROOT / "src/openvla_oft"), str(BUNDLE_ROOT / "src"), env.get("PYTHONPATH", "")])
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    completed = subprocess.run(
        cmd,
        cwd=str(script.parents[2]),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    log_path = val_out_dir / "closed_loop_eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "COMMAND:\n"
        + " ".join(cmd)
        + "\n\nSTDOUT:\n"
        + completed.stdout
        + "\n\nSTDERR:\n"
        + completed.stderr
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Closed-loop validation failed with exit code {completed.returncode}; see {log_path}")

    summary_path = val_out_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Closed-loop validation did not write {summary_path}")
    with summary_path.open("r") as f:
        summary = json.load(f)
    return {
        "success_rate": summary.get("success_rate"),
        "num_episodes": summary.get("num_episodes"),
        "num_scored": summary.get("num_scored"),
        "summary_path": str(summary_path),
        "log_path": str(log_path),
    }


def validation_score(
    args: argparse.Namespace,
    train_metrics: Mapping[str, float],
    val_metrics: Mapping[str, float],
    closed_loop_metrics: Optional[Mapping[str, Any]],
) -> float:
    metric = args.best_metric
    if metric == "auto":
        metric = "closed_loop_success_rate" if closed_loop_metrics else "embedding_val_loss"
    if metric == "closed_loop_success_rate":
        if closed_loop_metrics is None or closed_loop_metrics.get("success_rate") is None:
            return float("inf")
        return -float(closed_loop_metrics["success_rate"])
    if metric == "openvla_action_val_loss":
        value = val_metrics.get("openvla_action_loss")
        return float(value) if value is not None else float("inf")
    if metric == "openvla_action_val_r2_per_dim":
        dim_scores = openvla_per_dim_r2_values(val_metrics)
        if not dim_scores:
            value = val_metrics.get("openvla_action_r2_dim_mean")
            return -float(value) if value is not None else float("inf")
        return -float(sum(dim_scores) / len(dim_scores))
    return float(val_metrics.get("loss", train_metrics["loss"]))


def min_episode_timestamp(episodes: Sequence[SpikeEpisode]) -> float:
    minimum = 0.0
    found = False
    for episode in episodes:
        times = np.asarray(episode.timestamps, dtype=np.float32).reshape(-1)
        if times.size == 0:
            continue
        finite = times[np.isfinite(times)]
        if finite.size == 0:
            continue
        value = float(finite.min())
        minimum = value if not found else min(minimum, value)
        found = True
    return minimum if found else 0.0


def main() -> None:
    args = parse_args()
    if "train_rlds_dataset" not in " ".join(sys.argv):
        sys.argv.append("train_rlds_dataset")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    use_openvla_action_loss = bool(args.openvla_action_weight > 0.0)
    if use_openvla_action_loss and int(args.num_workers) != 0:
        log_message(args, "OpenVLA action loss builds processor-backed samples lazily; forcing --num_workers 0")
        args.num_workers = 0

    action_columns = parse_action_columns(args.action_columns)
    causal_window_seconds = float(args.causal_window_seconds or args.sequence_length)
    if args.causal_action_windows and causal_window_seconds <= 0.0:
        raise ValueError("--causal_window_seconds must be positive")
    if int(args.causal_action_stride) <= 0:
        raise ValueError("--causal_action_stride must be positive")
    if not np.isfinite(args.causal_chunk_seconds) or args.causal_chunk_seconds <= 0.0:
        raise ValueError("--causal_chunk_seconds must be positive and finite")
    if int(args.openvla_offline_action_stride) <= 0:
        raise ValueError("--openvla_offline_action_stride must be positive")
    if args.causal_action_windows and args.causal_window_mode in {"prefix", "same_bin", "chunk_prefix"}:
        model_sequence_length = float(args.sequence_length)
    elif args.causal_action_windows and args.causal_window_time_origin == "action":
        model_sequence_length = 0.0
    else:
        model_sequence_length = causal_window_seconds if args.causal_action_windows else float(args.sequence_length)
    if args.causal_action_windows and args.causal_window_mode in {"prefix", "same_bin", "chunk_prefix"}:
        log_message(
            args,
            f"Causal window mode={args.causal_window_mode}: encode timestamps on "
            f"[0, sequence_length={model_sequence_length:g}s]; "
            f"chunk_prefix lookahead={args.causal_chunk_seconds:g}s"
        )
        if model_sequence_length <= 1.0001:
            log_message(
                args,
                "Warning: episode-local windows with sequence_length≈1.0s will clip later spikes. "
                "Omit --sequence_length so seq2seq can auto-set max episode duration.",
            )
    selected_within_session = ""

    if args.within_session_split:
        selected_within_session, selected_session_count = resolve_within_session_name(
            args.train_dataset_dir,
            args.split,
            args.within_session,
        )
        log_message(
            args,
            "Within-session split selected "
            f"{selected_within_session} with {selected_session_count} episodes"
        )
        vocab_dataset_dirs = [args.train_dataset_dir]
        vocab_session_filter = selected_within_session
    else:
        vocab_dataset_dirs = [args.train_dataset_dir, args.val_dataset_dir]
        vocab_session_filter = None

    log_message(args, "Collecting unit vocabulary...")
    unit_to_token = collect_unit_vocab(vocab_dataset_dirs, args.split, vocab_session_filter)
    log_message(args, f"Loaded {len(unit_to_token)} unit ids")

    if args.within_session_split:
        log_message(args, "Loading within-session neural RLDS episodes...")
        session_episodes = load_spike_episodes(
            args.train_dataset_dir,
            args.split,
            unit_to_token,
            args.max_spikes,
            args.sequence_length,
            None,
            args.action_target_mode,
            len(action_columns),
            session_filter=selected_within_session,
            clip_timestamps=not args.causal_action_windows,
            timestamp_min=args.timestamp_min,
            load_openvla_fields=use_openvla_action_loss,
            clip_to_action_stop=args.causal_window_mode != "chunk_prefix",
        )
        train_episodes, val_episodes = split_within_session_episodes(session_episodes, args)
        split_mode = "shuffled" if args.within_session_shuffle else "ordered"
        log_message(
            args,
            f"Within-session {split_mode} split: "
            f"train={len(train_episodes)} val={len(val_episodes)} total={len(session_episodes)}"
        )
    else:
        log_message(args, "Loading train neural RLDS episodes...")
        train_episodes = load_spike_episodes(
            args.train_dataset_dir,
            args.split,
            unit_to_token,
            args.max_spikes,
            args.sequence_length,
            args.max_train_examples,
            args.action_target_mode,
            len(action_columns),
            clip_timestamps=not args.causal_action_windows,
            timestamp_min=args.timestamp_min,
            load_openvla_fields=use_openvla_action_loss,
            clip_to_action_stop=args.causal_window_mode != "chunk_prefix",
        )
        log_message(args, "Loading validation neural RLDS episodes...")
        val_episodes = load_spike_episodes(
            args.val_dataset_dir,
            args.split,
            unit_to_token,
            args.max_spikes,
            args.sequence_length,
            args.max_val_examples,
            args.action_target_mode,
            len(action_columns),
            clip_timestamps=not args.causal_action_windows,
            timestamp_min=args.timestamp_min,
            load_openvla_fields=use_openvla_action_loss,
            clip_to_action_stop=args.causal_window_mode != "chunk_prefix",
        )

    if not train_episodes:
        raise RuntimeError("No train episodes were loaded from the neural RLDS dataset")
    if args.within_session_split and not val_episodes:
        raise RuntimeError("Within-session split produced no held-out validation episodes")
    if args.within_session_split:
        configure_within_session_closed_loop_defaults(args, val_episodes)

    instructions = sorted({episode.instruction for episode in [*train_episodes, *val_episodes]})
    language_cache = build_language_embedding_cache(instructions, args.pretrained_checkpoint)
    train_episodes = [episode for episode in train_episodes if episode.instruction in language_cache.instruction_to_id]
    val_episodes = [episode for episode in val_episodes if episode.instruction in language_cache.instruction_to_id]

    if args.causal_action_windows:
        base_train_count = len(train_episodes)
        base_val_count = len(val_episodes)
        train_episodes = expand_causal_action_windows(
            train_episodes,
            causal_window_seconds,
            args.max_spikes,
            args.causal_action_stride,
            args.causal_window_time_origin,
            args.causal_window_mode,
            model_sequence_length,
            args.causal_chunk_seconds,
        )
        val_episodes = expand_causal_action_windows(
            val_episodes,
            causal_window_seconds,
            args.max_spikes,
            args.causal_action_stride,
            args.causal_window_time_origin,
            args.causal_window_mode,
            model_sequence_length,
            args.causal_chunk_seconds,
        )
        log_message(
            args,
            "Causal action windows: "
            f"train={len(train_episodes)} from {base_train_count} episodes, "
            f"val={len(val_episodes)} from {base_val_count} episodes, "
            f"mode={args.causal_window_mode} W={causal_window_seconds:g}s "
            f"stride={int(args.causal_action_stride)} origin={args.causal_window_time_origin}"
        )
        if not train_episodes:
            raise RuntimeError("Causal action window mode produced no train samples with step actions")
        if args.within_session_split and not val_episodes:
            raise RuntimeError("Causal action window mode produced no held-out validation samples")
    elif use_openvla_action_loss and args.openvla_offline_step_expand:
        base_train_count = len(train_episodes)
        base_val_count = len(val_episodes)
        train_episodes = expand_offline_teacher_forced_steps(
            train_episodes,
            args.openvla_offline_action_stride,
        )
        val_episodes = expand_offline_teacher_forced_steps(
            val_episodes,
            args.openvla_offline_action_stride,
        )
        log_message(
            args,
            "Offline teacher-forced OpenVLA steps: "
            f"train={len(train_episodes)} from {base_train_count} episodes, "
            f"val={len(val_episodes)} from {base_val_count} episodes, "
            f"shared full-episode spikes, stride={int(args.openvla_offline_action_stride)}"
        )
        if not train_episodes:
            raise RuntimeError("Offline step expansion produced no train samples with step actions")
        if args.within_session_split and not val_episodes:
            raise RuntimeError("Offline step expansion produced no held-out validation samples")

    if args.timestamp_min is not None:
        model_timestamp_min = float(args.timestamp_min)
    elif args.causal_action_windows and args.causal_window_time_origin == "action":
        model_timestamp_min = -causal_window_seconds
    else:
        model_timestamp_min = min(0.0, min_episode_timestamp([*train_episodes, *val_episodes]))
    if model_timestamp_min > model_sequence_length:
        raise ValueError(
            f"timestamp_min ({model_timestamp_min:g}) must be <= timestamp max ({model_sequence_length:g})"
        )

    openvla_context = build_openvla_action_training_context(args, device, len(action_columns))
    if openvla_context is not None:
        attach_openvla_action_targets(
            train_episodes,
            openvla_context.chunk_size,
            openvla_context.action_dim,
            args.openvla_action_anchor,
            args.action_target_mode,
            args.openvla_action_use_proprio,
        )
        attach_openvla_action_targets(
            val_episodes,
            openvla_context.chunk_size,
            openvla_context.action_dim,
            args.openvla_action_anchor,
            args.action_target_mode,
            args.openvla_action_use_proprio,
        )
        if args.openvla_action_loss_type in {"z_mse", "current_z_mse"}:
            stats_current_only = args.openvla_action_loss_type == "current_z_mse"
            action_loss_mean, action_loss_std = compute_openvla_action_loss_stats(
                train_episodes,
                openvla_context.action_dim,
                current_only=stats_current_only,
                normalize_fn=openvla_context.loss_model._normalize_actions,
            )
            openvla_context.loss_model.set_action_loss_stats(action_loss_mean, action_loss_std)
            log_message(
                args,
                "OpenVLA z-loss stats: "
                f"current_only={stats_current_only} "
                f"mean={action_loss_mean.tolist()} std={action_loss_std.tolist()}"
            )
        log_message(
            args,
            "OpenVLA action loss prepared: "
            f"chunk={openvla_context.chunk_size} action_dim={openvla_context.action_dim} "
            f"norm={getattr(openvla_context.loss_model, 'action_norm_type', 'none')} "
            f"unnorm_key={args.openvla_action_dataset_name} "
            f"train={len(train_episodes)} val={len(val_episodes)} "
            "(L1 on q01/q99-normalized actions; R2 on unnormalized pred vs raw GT)"
        )

    num_latents = int(args.num_latents) if args.num_latents > 0 else int(language_cache.max_length)
    unit_vocab = ordered_unit_vocab(unit_to_token)
    config = SpikeNeuralEncoderConfig(
        unit_vocab_size=len(unit_vocab) + 1,
        max_spikes=args.max_spikes,
        sequence_length=model_sequence_length,
        timestamp_min=model_timestamp_min,
        model_dim=args.model_dim,
        llm_dim=language_cache.embedding_dim,
        num_latents=num_latents,
        num_encoder_latents=args.num_encoder_latents,
        num_heads=args.num_heads,
        depth=args.depth,
        dropout=args.dropout,
        dim_head=args.dim_head,
        cross_heads=args.cross_heads,
        llm_projector_hidden_dim=args.llm_projector_hidden_dim,
        pooled_alignment_dim=args.pooled_alignment_dim,
    )
    model = SpikeNeuralLanguageBridge(config, unit_vocab=unit_vocab).to(device)
    if args.init_bridge_checkpoint:
        init_checkpoint_path = Path(args.init_bridge_checkpoint).expanduser()
        payload = torch.load(init_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        log_message(args, f"Loaded initial neural bridge checkpoint from {init_checkpoint_path}")

    if args.freeze_neural_bridge:
        model.requires_grad_(False)
        model.eval()
        log_message(args, "Frozen neural bridge parameters; training auxiliary/action-path parameters only")

    action_probe: Optional[EmbeddingActionProbe] = None
    action_mean: Optional[torch.Tensor] = None
    action_std: Optional[torch.Tensor] = None
    action_weights: Optional[torch.Tensor] = None
    if args.action_weight > 0.0:    #for auciliary MLP loss
        action_mean_cpu, action_std_cpu = compute_episode_action_stats(train_episodes, len(action_columns))
        action_mean = action_mean_cpu.to(device)
        action_std = action_std_cpu.to(device)
        action_weights = make_action_weights(action_columns, args.hand_action_weight).to(device)
        action_probe = EmbeddingActionProbe(
            llm_dim=language_cache.embedding_dim,
            action_dim=len(action_columns),
            hidden_dim=args.action_probe_hidden_dim,
            dropout=args.dropout,
        ).to(device)

    openvla_action_train_builder = openvla_context.train_builder if openvla_context is not None else None
    openvla_action_val_builder = openvla_context.val_builder if openvla_context is not None else None
    openvla_collator = openvla_context.collator if openvla_context is not None else None
    openvla_action_loss_model = openvla_context.loss_model if openvla_context is not None else None
    spike_collator = SpikeBatchCollator(openvla_collator)

    train_dataset = SpikeEpisodeDataset(
        train_episodes,
        language_cache,
        openvla_action_train_builder,
        language_alignment_target=args.language_alignment_target,
        openvla_action_replace_span=args.openvla_action_replace_span,
    )
    val_dataset = SpikeEpisodeDataset(
        val_episodes,
        language_cache,
        openvla_action_val_builder,
        language_alignment_target=args.language_alignment_target,
        openvla_action_replace_span=args.openvla_action_replace_span,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=spike_collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=spike_collator,
    )

    optimizer_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if action_probe is not None:
        optimizer_params += [parameter for parameter in action_probe.parameters() if parameter.requires_grad]
    if openvla_action_loss_model is not None:
        optimizer_params += openvla_action_loss_model.trainable_parameters()
    if not optimizer_params:
        raise ValueError("No trainable parameters. Disable --freeze_neural_bridge or enable/train an auxiliary module.")
    optimizer = torch.optim.AdamW(optimizer_params, lr=args.lr, weight_decay=args.weight_decay)
    target_bank, target_bank_mask = make_target_bank(language_cache, args.language_alignment_target)
    target_bank = target_bank.to(device)
    target_bank_mask = target_bank_mask.to(device)
    target_pool = torch.nn.functional.normalize(masked_mean(target_bank, target_bank_mask), dim=-1).detach()

    if args.debug_training:
        run_training_debug_probe(
            args,
            model,
            action_probe,
            train_episodes,
            val_episodes,
            train_loader,
            target_bank,
            target_bank_mask,
            device,
            action_mean,
            action_std,
            action_weights,
            openvla_action_loss_model,
            optimizer,
            optimizer_params,
        )
        return

    metadata = {
        "language_checkpoint": str(Path(args.pretrained_checkpoint).expanduser()),
        "train_dataset_dir": str(Path(args.train_dataset_dir).expanduser()),
        "val_dataset_dir": str(Path(args.val_dataset_dir).expanduser()),
        "instruction_to_id": language_cache.instruction_to_id,
        "lengths": language_cache.lengths,
        "token_ids": language_cache.token_ids,
        "unit_to_token": unit_to_token,
        "unit_vocab": unit_vocab,
        "train_rows": int(len(train_dataset)),
        "val_rows": int(len(val_dataset)),
        "within_session_split": bool(args.within_session_split),
        "within_session": selected_within_session,
        "within_session_train_fraction": args.within_session_train_fraction,
        "within_session_train_count": args.within_session_train_count,
        "within_session_val_count": args.within_session_val_count,
        "within_session_shuffle": bool(args.within_session_shuffle),
        "train_sessions": episode_session_counts(train_episodes),
        "val_sessions": episode_session_counts(val_episodes),
        "effective_val_dataset_dir": str(
            Path(args.train_dataset_dir if args.within_session_split else args.val_dataset_dir).expanduser()
        ),
        "action_columns": list(action_columns),
        "action_mean": action_mean.detach().cpu().tolist() if action_mean is not None else None,
        "action_std": action_std.detach().cpu().tolist() if action_std is not None else None,
        "action_loss_weights": action_weights.detach().cpu().tolist() if action_weights is not None else None,
        "action_target_mode": args.action_target_mode,
        "causal_action_windows": bool(args.causal_action_windows),
        "causal_window_seconds": causal_window_seconds if args.causal_action_windows else None,
        "causal_window_time_origin": args.causal_window_time_origin if args.causal_action_windows else None,
        "causal_window_mode": args.causal_window_mode if args.causal_action_windows else None,
        "causal_chunk_seconds": args.causal_chunk_seconds if args.causal_action_windows else None,
        "timestamp_min": model_timestamp_min,
        "causal_action_stride": int(args.causal_action_stride),
        "openvla_offline_step_expand": bool(args.openvla_offline_step_expand) and not bool(args.causal_action_windows),
        "openvla_offline_action_stride": int(args.openvla_offline_action_stride),
        "uses_action_probe": action_probe is not None,
        "uses_openvla_action_loss": openvla_action_loss_model is not None,
        "freeze_neural_bridge": bool(args.freeze_neural_bridge),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in optimizer_params)),
        "openvla_lora_enabled": bool(args.openvla_lora_enable),
        "openvla_lora_config": openvla_context.openvla_lora_config if openvla_context is not None else {},
        "openvla_lora_trainable_params": (
            int(openvla_action_loss_model.trainable_parameter_count())
            if openvla_action_loss_model is not None
            else 0
        ),
        "openvla_action_train_action_head": bool(args.openvla_action_train_action_head),
        "openvla_action_train_proprio_projector": bool(args.openvla_action_train_proprio_projector),
        "openvla_action_weight": float(args.openvla_action_weight),
        "language_alignment_target": args.language_alignment_target,
        "pooled_cosine_weight": float(args.pooled_cosine_weight),
        "pooled_mp_contrastive_weight": float(args.pooled_mp_contrastive_weight),
        "pooled_mp_contrastive_logit_scale": float(args.pooled_mp_contrastive_logit_scale),
        "pooled_alignment_dim": int(args.pooled_alignment_dim),
        "openvla_action_replace_span": args.openvla_action_replace_span,
        "openvla_action_neural_blend_alpha": float(args.openvla_action_neural_blend_alpha),
        "openvla_input_preprocessing": args.openvla_input_preprocessing,
        "openvla_action_conditioning_mode": args.openvla_action_conditioning_mode,
        "openvla_action_neural_token_mask_mode": args.openvla_action_neural_token_mask_mode,
        "openvla_action_prompt_mode": args.openvla_action_prompt_mode,
        "openvla_action_neural_prompt_text": args.openvla_action_neural_prompt_text,
        "openvla_action_train_language_dropout": float(args.openvla_action_train_language_dropout),
        "openvla_action_val_language_dropout": (
            float(args.openvla_action_val_language_dropout)
            if args.openvla_action_val_language_dropout is not None
            else float(args.openvla_action_train_language_dropout)
        ),
        "openvla_action_chunk_size": openvla_context.chunk_size if openvla_context is not None else None,
        "openvla_action_dim": openvla_context.action_dim if openvla_context is not None else None,
        "openvla_proprio_dim": openvla_context.proprio_dim if openvla_context is not None else None,
        "openvla_action_anchor": args.openvla_action_anchor,
        "init_bridge_checkpoint": str(Path(args.init_bridge_checkpoint).expanduser()) if args.init_bridge_checkpoint else "",
        "epoch_offset": int(args.epoch_offset),
        "encoder_type": "spike_token_latents",
        "uses_start_end_unit_tokens": True,
        "input_token_type_names": {
            str(INPUT_TOKEN_TYPE_SPIKE): "spike",
            str(INPUT_TOKEN_TYPE_START): "unit_start",
            str(INPUT_TOKEN_TYPE_END): "unit_end",
        },
        "args": vars(args),
    }

    metrics_path = out_dir / "metrics.jsonl"
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    best_retrieval_path = out_dir / "best_retrieval.pt"
    best_val = float("inf")
    best_retrieval = float("-inf")
    wandb_run = init_wandb_run(args, out_dir, metadata)
    global_step = 0

    epoch_start = int(args.epoch_offset) + 1
    epoch_end = int(args.epoch_offset) + int(args.epochs)
    for epoch in range(epoch_start, epoch_end + 1):
        if args.freeze_neural_bridge:
            model.eval()
        else:
            model.train()
        if action_probe is not None:
            action_probe.train()
        if openvla_action_loss_model is not None:
            openvla_action_loss_model.train()
        metric_sums: Dict[str, float] = {}
        total_count = 0
        train_openvla_pred_chunks: List[torch.Tensor] = []
        train_openvla_target_chunks: List[torch.Tensor] = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epoch_end}", unit="batch", disable=args.quiet)
        for step, batch in enumerate(progress, start=1):
            _, metrics, openvla_pred, openvla_target = compute_losses(
                model,
                action_probe,
                batch,
                device,
                args.contrastive_weight,
                args.retrieval_ce_weight,
                args.retrieval_ce_label_smoothing,
                args.retrieval_ce_logit_scale,
                args.alignment_gap_weight,
                args.alignment_gap_margin,
                target_pool,
                args.pooled_cosine_weight,
                args.pooled_mp_contrastive_weight,
                args.pooled_mp_contrastive_logit_scale,
                args.token_cosine_weight,
                args.token_mse_weight,
                args.token_norm_weight,
                args.action_weight,
                action_mean,
                action_std,
                action_weights,
                openvla_action_loss_model,
                args.openvla_action_weight,
            )
            loss = metrics["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optimizer_params, max_norm=1.0)
            optimizer.step()
            global_step += 1
            if (
                wandb_run is not None
                and int(args.wandb_log_every) > 0
                and global_step % int(args.wandb_log_every) == 0
            ):
                log_wandb_batch_metrics(wandb_run, metrics, epoch, step, global_step)

            batch_size = int(batch["instruction_id"].numel())
            total_count += batch_size
            for name, value in metrics.items():
                metric_sums[name] = metric_sums.get(name, 0.0) + float(value.item()) * batch_size
            postfix = {"loss": metric_sums["loss"] / max(total_count, 1)}
            if "token_cosine_loss" in metric_sums:
                postfix["tok_cos"] = metric_sums["token_cosine_loss"] / max(total_count, 1)
            if "action_loss" in metric_sums:
                postfix["act"] = metric_sums["action_loss"] / max(total_count, 1)
                postfix["hand_mae"] = metric_sums.get("hand_action_mae", 0.0) / max(total_count, 1)
            if "openvla_action_loss" in metric_sums:
                postfix["vla_act"] = metric_sums["openvla_action_loss"] / max(total_count, 1)
            progress.set_postfix(**postfix)
            if openvla_pred is not None and openvla_target is not None:
                train_openvla_pred_chunks.append(openvla_pred.detach().cpu())
                train_openvla_target_chunks.append(openvla_target.detach().cpu())

            if args.max_train_steps is not None and step >= args.max_train_steps:
                break

        train_metrics = {name: value / max(total_count, 1) for name, value in metric_sums.items()}
        train_metrics.update(openvla_pooled_r2_metrics(train_openvla_pred_chunks, train_openvla_target_chunks))
        val_metrics = (
            evaluate(
                model,
                action_probe,
                val_loader,
                target_bank,
                target_bank_mask,
                device,
                args,
                action_mean,
                action_std,
                action_weights,
                openvla_action_loss_model,
            )
            if len(val_dataset) > 0
            else {}
        )

        closed_loop_metrics: Optional[Dict[str, Any]] = None
        should_run_closed_loop = (
            args.closed_loop_val
            and epoch >= args.closed_loop_val_start_epoch
            and args.closed_loop_val_every > 0
            and (epoch - args.closed_loop_val_start_epoch) % args.closed_loop_val_every == 0
        )
        if should_run_closed_loop:
            eval_checkpoint_path = out_dir / "closed_loop_val" / f"epoch_{epoch:04d}" / "bridge.pt"
            save_spike_neural_bridge_checkpoint(
                eval_checkpoint_path,
                model,
                metadata=metadata,
                openvla_action_loss_model=openvla_action_loss_model,
            )
            closed_loop_metrics = run_closed_loop_validation(args, eval_checkpoint_path, out_dir, epoch)

        payload: Dict[str, Any] = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        if closed_loop_metrics is not None:
            payload["closed_loop_val"] = closed_loop_metrics
        if args.print_epoch_metrics:
            log_message(args, json.dumps(payload, indent=2))
        write_metrics(metrics_path, payload)
        log_wandb_epoch_metrics(wandb_run, payload, global_step)

        if epoch % args.save_every == 0:
            save_spike_neural_bridge_checkpoint(
                latest_path,
                model,
                metadata=metadata,
                openvla_action_loss_model=openvla_action_loss_model,
            )
        val_score = validation_score(args, train_metrics, val_metrics, closed_loop_metrics)
        if val_score < best_val:
            best_val = val_score
            save_spike_neural_bridge_checkpoint(
                best_path,
                model,
                metadata=metadata,
                openvla_action_loss_model=openvla_action_loss_model,
            )
        retrieval_top1 = val_metrics.get("retrieval_top1")
        if retrieval_top1 is not None and float(retrieval_top1) > best_retrieval:
            best_retrieval = float(retrieval_top1)
            save_spike_neural_bridge_checkpoint(
                best_retrieval_path,
                model,
                metadata=metadata,
                openvla_action_loss_model=openvla_action_loss_model,
            )

    save_spike_neural_bridge_checkpoint(
                latest_path,
                model,
                metadata=metadata,
                openvla_action_loss_model=openvla_action_loss_model,
            )
    if wandb_run is not None:
        wandb_run.finish()
    log_message(args, f"Saved latest checkpoint to {latest_path}")
    log_message(args, f"Saved best checkpoint to {best_path}")
    log_message(args, f"Saved best retrieval checkpoint to {best_retrieval_path}")


if __name__ == "__main__":
    main()
