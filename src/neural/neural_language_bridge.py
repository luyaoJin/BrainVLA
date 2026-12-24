"""Neural-to-language embedding bridge for OpenVLA evaluation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


LLAMA_EMPTY_TOKEN_ID = 29871
LLAMA_STOP_TOKEN_ID = 2
OPENVLA_PROMPT_PREFIX = "In: What action should the robot take to "
OPENVLA_PROMPT_SUFFIX = "?\nOut:"
DEFAULT_ACTION_COLUMNS = (
    "vel_x",
    "vel_y",
    "vel_z",
    "vel_roll",
    "vel_pinch",
    "vel_scoop",
    "vel_thumb_abduction",
)


def build_openvla_prompt(instruction: str) -> str:
    return f"{OPENVLA_PROMPT_PREFIX}{str(instruction).lower()}{OPENVLA_PROMPT_SUFFIX}"


def token_ids_for_instruction(tokenizer: Any, instruction: str) -> List[int]:
    ids = list(tokenizer(build_openvla_prompt(instruction), add_special_tokens=True).input_ids)
    if not ids or ids[-1] != LLAMA_EMPTY_TOKEN_ID:
        ids.append(LLAMA_EMPTY_TOKEN_ID)
    return ids + [LLAMA_STOP_TOKEN_ID]


def _find_subsequence(values: Sequence[int], query: Sequence[int]) -> int:
    if not query or len(query) > len(values):
        return -1
    last_start = len(values) - len(query)
    for start in range(last_start + 1):
        if list(values[start : start + len(query)]) == list(query):
            return start
    return -1


def instruction_span_mask_for_instruction(tokenizer: Any, instruction: str) -> List[bool]:
    """Return a token mask for only the task instruction inside the OpenVLA prompt."""

    prompt = build_openvla_prompt(instruction)
    normalized_instruction = str(instruction).lower()
    full_ids = token_ids_for_instruction(tokenizer, instruction)
    mask = [False] * len(full_ids)
    instruction_start = prompt.find(normalized_instruction, len(OPENVLA_PROMPT_PREFIX) - 1)
    if instruction_start < 0:
        instruction_start = len(OPENVLA_PROMPT_PREFIX)
    instruction_end = instruction_start + len(normalized_instruction)

    try:
        encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
        offsets = list(encoded.offset_mapping)
        for idx, (start, end) in enumerate(offsets[: len(mask)]):
            if end > instruction_start and start < instruction_end and end > start:
                mask[idx] = True
        if any(mask):
            return mask
    except (NotImplementedError, TypeError, ValueError, AttributeError):
        pass

    base_ids = list(tokenizer(prompt, add_special_tokens=True).input_ids)
    for candidate in (normalized_instruction, " " + normalized_instruction):
        candidate_ids = list(tokenizer(candidate, add_special_tokens=False).input_ids)
        start = _find_subsequence(base_ids, candidate_ids)
        if start >= 0:
            for idx in range(start, min(start + len(candidate_ids), len(mask))):
                mask[idx] = True
            return mask

    prefix_ids = list(tokenizer(OPENVLA_PROMPT_PREFIX, add_special_tokens=True).input_ids)
    suffix_ids = list(tokenizer(OPENVLA_PROMPT_SUFFIX, add_special_tokens=False).input_ids)
    start = min(len(prefix_ids), len(mask))
    end = max(start, min(len(base_ids) - len(suffix_ids), len(mask)))
    for idx in range(start, end):
        mask[idx] = True
    return mask


def resolve_row_instruction(
    epoch_index: int,
    primary_task_tag: Any,
    instructions_by_epoch: Mapping[int, str],
) -> str:
    instruction = instructions_by_epoch.get(int(epoch_index))
    if instruction:
        return instruction
    return str(primary_task_tag)


@dataclass
class NeuralLanguageEncoderConfig:
    input_dim: int = 176
    window_size: int = 16
    model_dim: int = 256
    llm_dim: int = 4096
    num_latents: int = 32
    num_output_tokens: int = 32
    num_heads: int = 8
    depth: int = 4
    dropout: float = 0.1


class FeedForward(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralLatentLanguageEncoder(nn.Module):

    def __init__(self, config: NeuralLanguageEncoderConfig) -> None:
        super().__init__()
        if config.model_dim % config.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")

        self.config = config
        self.unit_emb = nn.Embedding(config.input_dim, config.model_dim)
        self.time_emb = nn.Embedding(config.window_size, config.model_dim)
        self.count_proj = nn.Sequential(
            nn.Linear(1, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        self.input_norm = nn.LayerNorm(config.model_dim)

        self.latent_tokens = nn.Parameter(torch.randn(config.num_latents, config.model_dim) * 0.02)
        self.encoder_cross_attn = nn.MultiheadAttention(
            config.model_dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder_cross_norm = nn.LayerNorm(config.model_dim)
        self.encoder_cross_ffn = FeedForward(config.model_dim, config.dropout)
        self.dropout = nn.Dropout(config.dropout)

        self.proc_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=config.model_dim,
                    nhead=config.num_heads,
                    dim_feedforward=config.model_dim * 4,
                    dropout=config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(config.depth)
            ]
        )

        self.output_queries = nn.Parameter(torch.randn(config.num_output_tokens, config.model_dim) * 0.02)
        self.output_cross_attn = nn.MultiheadAttention(
            config.model_dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(config.model_dim)
        self.output_ffn = FeedForward(config.model_dim, config.dropout)
        self.to_llm = nn.Sequential(
            nn.LayerNorm(config.model_dim),
            nn.Linear(config.model_dim, config.llm_dim),
        )

    def _pad_or_trim_window(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f"Expected neural input with shape (B, W, C), got {tuple(x.shape)}")
        if x.shape[-1] != self.config.input_dim:
            raise ValueError(f"Expected {self.config.input_dim} neural units, got {x.shape[-1]}")

        if x.shape[1] > self.config.window_size:
            return x[:, -self.config.window_size :, :]
        if x.shape[1] == self.config.window_size:
            return x

        pad = x.new_zeros(x.shape[0], self.config.window_size - x.shape[1], x.shape[2])
        return torch.cat([pad, x], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_or_trim_window(x)
        batch_size, window_size, input_dim = x.shape

        unit_ids = torch.arange(input_dim, device=x.device).repeat(window_size)
        time_ids = torch.arange(window_size, device=x.device).repeat_interleave(input_dim)
        count_tokens = self.count_proj(x.reshape(batch_size, window_size * input_dim, 1))
        tokens = count_tokens + self.unit_emb(unit_ids).unsqueeze(0) + self.time_emb(time_ids).unsqueeze(0)
        tokens = self.input_norm(tokens)

        latents = self.latent_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        attended, _ = self.encoder_cross_attn(latents, tokens, tokens, need_weights=False)
        latents = latents + self.dropout(attended)
        latents = latents + self.dropout(self.encoder_cross_ffn(self.encoder_cross_norm(latents)))

        for layer in self.proc_layers:
            latents = layer(latents)

        outputs = self.output_queries.unsqueeze(0).expand(batch_size, -1, -1)
        decoded, _ = self.output_cross_attn(outputs, latents, latents, need_weights=False)
        outputs = outputs + self.dropout(decoded)
        outputs = outputs + self.dropout(self.output_ffn(self.output_norm(outputs)))
        return self.to_llm(outputs)


class NeuralLanguageBridge(nn.Module):
    """Normalizes neural counts and maps them into OpenVLA language embedding space."""

    def __init__(
        self,
        config: NeuralLanguageEncoderConfig,
        input_mean: Optional[torch.Tensor] = None,
        input_std: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = NeuralLatentLanguageEncoder(config)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

        mean = torch.zeros(config.input_dim, dtype=torch.float32) if input_mean is None else input_mean.float()
        std = torch.ones(config.input_dim, dtype=torch.float32) if input_std is None else input_std.float()
        self.register_buffer("input_mean", mean.reshape(1, 1, config.input_dim))
        self.register_buffer("input_std", std.reshape(1, 1, config.input_dim).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        x = x.float()
        x = torch.log1p(x.clamp_min(0.0))
        x = (x - self.input_mean) / self.input_std
        return self.encoder(x)


@dataclass
class LanguageEmbeddingCache:
    embeddings: Dict[str, torch.Tensor]
    masks: Dict[str, torch.Tensor]
    instruction_masks: Dict[str, torch.Tensor]
    lengths: Dict[str, int]
    token_ids: Dict[str, List[int]]
    instruction_to_id: Dict[str, int]
    max_length: int
    embedding_dim: int


def _find_embedding_weight(checkpoint_dir: Path) -> torch.Tensor:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to read OpenVLA token embeddings. "
            "Run this script with the OpenVLA virtualenv Python."
        ) from exc

    tensor_key = "language_model.model.embed_tokens.weight"
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r") as f:
            index = json.load(f)
        shard_name = index["weight_map"][tensor_key]
        with safe_open(str(checkpoint_dir / shard_name), framework="pt", device="cpu") as shard:
            return shard.get_tensor(tensor_key).float()

    for shard_path in sorted(checkpoint_dir.glob("*.safetensors")):
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            if tensor_key in shard.keys():
                return shard.get_tensor(tensor_key).float()

    raise FileNotFoundError(f"Could not find {tensor_key!r} in {checkpoint_dir}")


def build_language_embedding_cache(
    instructions: Iterable[str],
    checkpoint_dir: str | Path,
) -> LanguageEmbeddingCache:
    from transformers import AutoTokenizer

    checkpoint_path = Path(checkpoint_dir).expanduser()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), trust_remote_code=True)
    embedding_weight = _find_embedding_weight(checkpoint_path)

    unique_instructions = sorted({str(instruction).strip() for instruction in instructions if str(instruction).strip()})
    token_ids: Dict[str, List[int]] = {
        instruction: token_ids_for_instruction(tokenizer, instruction) for instruction in unique_instructions
    }
    max_length = max(len(ids) for ids in token_ids.values())
    embedding_dim = int(embedding_weight.shape[1])

    embeddings: Dict[str, torch.Tensor] = {}
    masks: Dict[str, torch.Tensor] = {}
    instruction_masks: Dict[str, torch.Tensor] = {}
    lengths: Dict[str, int] = {}
    instruction_to_id = {instruction: idx for idx, instruction in enumerate(unique_instructions)}

    for instruction, ids in token_ids.items():
        target = embedding_weight[torch.tensor(ids, dtype=torch.long)]
        padded = torch.zeros(max_length, embedding_dim, dtype=torch.float32)
        mask = torch.zeros(max_length, dtype=torch.bool)
        instruction_mask = torch.zeros(max_length, dtype=torch.bool)
        span_mask = torch.tensor(instruction_span_mask_for_instruction(tokenizer, instruction), dtype=torch.bool)
        padded[: target.shape[0]] = target
        mask[: target.shape[0]] = True
        instruction_mask[: min(span_mask.shape[0], max_length)] = span_mask[:max_length]
        embeddings[instruction] = padded
        masks[instruction] = mask
        instruction_masks[instruction] = instruction_mask
        lengths[instruction] = int(target.shape[0])

    return LanguageEmbeddingCache(
        embeddings=embeddings,
        masks=masks,
        instruction_masks=instruction_masks,
        lengths=lengths,
        token_ids=token_ids,
        instruction_to_id=instruction_to_id,
        max_length=max_length,
        embedding_dim=embedding_dim,
    )


def compute_log_count_stats(x_neural: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    x = np.log1p(x_neural.astype(np.float32))
    mean = torch.from_numpy(x.mean(axis=0))
    std = torch.from_numpy(x.std(axis=0)).clamp_min(1e-6)
    return mean, std


def split_indices_by_epoch(
    epoch_index: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    epochs = np.unique(epoch_index.astype(np.int64))
    rng.shuffle(epochs)
    num_val = max(1, int(round(len(epochs) * val_fraction))) if val_fraction > 0 else 0
    val_epochs = set(int(epoch) for epoch in epochs[:num_val])

    all_indices = np.arange(len(epoch_index), dtype=np.int64)
    if not val_epochs:
        return all_indices, np.asarray([], dtype=np.int64)

    is_val = np.asarray([int(epoch) in val_epochs for epoch in epoch_index], dtype=bool)
    return all_indices[~is_val], all_indices[is_val]


class AlignedNeuralLanguageDataset(Dataset):
    def __init__(
        self,
        npz_path: str | Path,
        instructions_by_epoch: Mapping[int, str],
        language_cache: LanguageEmbeddingCache,
        window_size: int,
        indices: Optional[Sequence[int]] = None,
        action_column_names: Optional[Sequence[str]] = DEFAULT_ACTION_COLUMNS,
    ) -> None:
        self.npz_path = str(Path(npz_path).expanduser())
        data = np.load(self.npz_path, allow_pickle=True)
        self.x_neural = data["X_neural"]
        self.epoch_index = data["epoch_index"].astype(np.int64)
        self.primary_task_tag = data["primary_task_tag"]
        self.window_size = int(window_size)
        self.instructions_by_epoch = dict(instructions_by_epoch)
        self.language_cache = language_cache
        self.indices = np.asarray(indices if indices is not None else np.arange(len(self.x_neural)), dtype=np.int64)
        self.action_column_names = tuple(action_column_names) if action_column_names is not None else ()
        self.actions: Optional[np.ndarray] = None
        self.action_indices: Optional[np.ndarray] = None

        if self.action_column_names:
            if "Y_kinematics" not in data.files or "Y_column_names" not in data.files:
                raise KeyError(
                    f"{self.npz_path} does not contain Y_kinematics/Y_column_names needed for action targets"
                )
            column_to_index = {str(name): idx for idx, name in enumerate(data["Y_column_names"].tolist())}
            missing = [name for name in self.action_column_names if name not in column_to_index]
            if missing:
                raise KeyError(f"Action columns not found in {self.npz_path}: {missing}")
            self.actions = data["Y_kinematics"].astype(np.float32)
            self.action_indices = np.asarray([column_to_index[name] for name in self.action_column_names], dtype=np.int64)

        self.epoch_first_index: Dict[int, int] = {}
        for row_idx, epoch in enumerate(self.epoch_index):
            self.epoch_first_index.setdefault(int(epoch), row_idx)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _window_for_row(self, row_idx: int) -> np.ndarray:
        epoch = int(self.epoch_index[row_idx])
        epoch_start = self.epoch_first_index[epoch]
        start = max(epoch_start, row_idx - self.window_size + 1)
        window = self.x_neural[start : row_idx + 1].astype(np.float32)
        if window.shape[0] < self.window_size:
            pad = np.zeros((self.window_size - window.shape[0], self.x_neural.shape[1]), dtype=np.float32)
            window = np.concatenate([pad, window], axis=0)
        return window

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row_idx = int(self.indices[index])
        epoch = int(self.epoch_index[row_idx])
        instruction = resolve_row_instruction(epoch, self.primary_task_tag[row_idx], self.instructions_by_epoch)
        if instruction not in self.language_cache.embeddings:
            raise KeyError(f"Instruction {instruction!r} was not found in the language embedding cache")

        sample: Dict[str, torch.Tensor] = {
            "neural": torch.from_numpy(self._window_for_row(row_idx)),
            "target_embeddings": self.language_cache.embeddings[instruction],
            "target_mask": self.language_cache.masks[instruction],
            "instruction_mask": self.language_cache.instruction_masks[instruction],
            "instruction_id": torch.tensor(self.language_cache.instruction_to_id[instruction], dtype=torch.long),
            "row_index": torch.tensor(row_idx, dtype=torch.long),
            "epoch_index": torch.tensor(epoch, dtype=torch.long),
        }
        if self.actions is not None and self.action_indices is not None:
            sample["target_action"] = torch.from_numpy(self.actions[row_idx, self.action_indices])
        return sample


def collate_bridge_batch(samples: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    batch = {
        "neural": torch.stack([sample["neural"] for sample in samples]),
        "target_embeddings": torch.stack([sample["target_embeddings"] for sample in samples]),
        "target_mask": torch.stack([sample["target_mask"] for sample in samples]),
        "instruction_mask": torch.stack([sample["instruction_mask"] for sample in samples]),
        "instruction_id": torch.stack([sample["instruction_id"] for sample in samples]),
        "row_index": torch.stack([sample["row_index"] for sample in samples]),
        "epoch_index": torch.stack([sample["epoch_index"] for sample in samples]),
    }
    if "target_action" in samples[0]:
        batch["target_action"] = torch.stack([sample["target_action"] for sample in samples])
    return batch


def masked_mean(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(sequence.dtype).unsqueeze(-1)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (sequence * mask_f).sum(dim=1) / denom


def masked_cosine_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    cosine = F.cosine_similarity(pred.float(), target.float(), dim=-1)
    mask_f = mask.to(cosine.dtype)
    return 1.0 - ((cosine * mask_f).sum() / mask_f.sum().clamp_min(1.0))


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    residual = (pred.float() - target.float()).pow(2)
    mask_f = mask.to(residual.dtype).unsqueeze(-1)
    denom = (mask_f.sum() * residual.shape[-1]).clamp_min(1.0)
    return (residual * mask_f).sum() / denom


def masked_norm_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_norm = pred.float().norm(dim=-1).clamp_min(1e-6)
    target_norm = target.float().norm(dim=-1).clamp_min(1e-6)
    residual = (torch.log(pred_norm) - torch.log(target_norm)).pow(2)
    mask_f = mask.to(residual.dtype)
    return (residual * mask_f).sum() / mask_f.sum().clamp_min(1.0)


def multi_positive_contrastive_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    instruction_id: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    pred_pool = F.normalize(masked_mean(pred, mask), dim=-1)
    target_pool = F.normalize(masked_mean(target, mask), dim=-1)
    logits = logit_scale.float().clamp(max=100.0) * pred_pool.float() @ target_pool.float().t()
    positives = instruction_id[:, None].eq(instruction_id[None, :])

    neg_inf = torch.finfo(logits.dtype).min
    pos_logits = logits.masked_fill(~positives, neg_inf)
    loss_i = -(torch.logsumexp(pos_logits, dim=1) - torch.logsumexp(logits, dim=1))
    loss_t = -(torch.logsumexp(pos_logits.t(), dim=1) - torch.logsumexp(logits.t(), dim=1))
    return 0.5 * (loss_i.mean() + loss_t.mean())


def save_neural_bridge_checkpoint(
    path: str | Path,
    model: NeuralLanguageBridge,
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "metadata": dict(metadata or {}),
        },
        output_path,
    )


def load_neural_bridge_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Tuple[NeuralLanguageBridge, Dict[str, Any]]:
    payload = torch.load(Path(path).expanduser(), map_location=map_location, weights_only=False)
    config = NeuralLanguageEncoderConfig(**payload["config"])
    model = NeuralLanguageBridge(config)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload


class NeuralEmbeddingProvider:
    """Loads a trained bridge and returns neural prompt embeddings for eval rows."""

    def __init__(
        self,
        bridge_checkpoint: str | Path,
        npz_path: str | Path,
        language_checkpoint: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        cache_embeddings: bool = True,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model, self.payload = load_neural_bridge_checkpoint(bridge_checkpoint, map_location="cpu")
        self.model.to(self.device)
        self.model.eval()

        data = np.load(Path(npz_path).expanduser(), allow_pickle=True)
        self.x_neural = data["X_neural"]
        self.epoch_index = data["epoch_index"].astype(np.int64)
        self.window_size = int(self.model.config.window_size)
        self.cache_embeddings = bool(cache_embeddings)
        self._embedding_cache: Dict[Tuple[int, str], torch.Tensor] = {}

        self.epoch_first_index: Dict[int, int] = {}
        for row_idx, epoch in enumerate(self.epoch_index):
            self.epoch_first_index.setdefault(int(epoch), row_idx)

        metadata = self.payload.get("metadata", {})
        self.language_checkpoint = str(language_checkpoint or metadata.get("language_checkpoint", ""))
        self.tokenizer = None
        self._length_cache: Dict[str, int] = {}
        if self.language_checkpoint:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.language_checkpoint, trust_remote_code=True)

    def _window_for_row(self, row_idx: int) -> torch.Tensor:
        if row_idx < 0:
            raise IndexError(f"Neural row index {row_idx} is outside [0, {len(self.x_neural)})")
        if row_idx >= len(self.x_neural):
            row_idx = len(self.x_neural) - 1
        epoch = int(self.epoch_index[row_idx])
        epoch_start = self.epoch_first_index[epoch]
        start = max(epoch_start, row_idx - self.window_size + 1)
        window = self.x_neural[start : row_idx + 1].astype(np.float32)
        if window.shape[0] < self.window_size:
            pad = np.zeros((self.window_size - window.shape[0], self.x_neural.shape[1]), dtype=np.float32)
            window = np.concatenate([pad, window], axis=0)
        return torch.from_numpy(window)

    def _length_for_instruction(self, instruction: str) -> int:
        if instruction in self._length_cache:
            return self._length_cache[instruction]
        if self.tokenizer is None:
            length = int(self.model.config.num_output_tokens)
        else:
            length = len(token_ids_for_instruction(self.tokenizer, instruction))
        length = min(length, int(self.model.config.num_output_tokens))
        self._length_cache[instruction] = length
        return length

    @torch.inference_mode()
    def get(self, row_idx: int, instruction: str) -> torch.Tensor:
        cache_key = (int(row_idx), str(instruction))
        if self.cache_embeddings and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        window = self._window_for_row(int(row_idx)).unsqueeze(0).to(self.device)
        embeddings = self.model(window)[0]
        embeddings = embeddings[: self._length_for_instruction(instruction)].float().cpu()
        if self.cache_embeddings:
            self._embedding_cache[cache_key] = embeddings
        return embeddings
