"""Shared fixed-slot prompt construction for training and closed-loop inference."""
from dataclasses import dataclass
import torch


@dataclass
class FixedNeuralPrompt:
    prefix_ids: list[int]
    suffix_ids: list[int]
    num_slots: int = 8

    @classmethod
    def from_tokenizer(cls, tokenizer, num_slots=8):
        prefix = list(tokenizer('In: What action should the robot take to', add_special_tokens=True).input_ids)
        suffix = list(tokenizer('?\nOut:', add_special_tokens=False).input_ids)
        if suffix[-1] != 29871:
            suffix.append(29871)
        return cls(prefix, suffix, num_slots)

    @property
    def ids(self):
        # Placeholder IDs are never used as language content: all slots are replaced.
        return self.prefix_ids + [1] * self.num_slots + self.suffix_ids

    def prompt_tensor(self, batch_size, device):
        return torch.tensor(self.ids, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)

    def splice(self, input_embeddings, neural_embeddings):
        start = len(self.prefix_ids)
        if neural_embeddings.shape != (input_embeddings.shape[0], self.num_slots, input_embeddings.shape[-1]):
            raise ValueError(f'Expected all {self.num_slots} neural slots; got {neural_embeddings.shape}')
        result = input_embeddings.clone()
        result[:, start:start+self.num_slots] = neural_embeddings.to(result)
        return result

    def action_batch(self, batch, action_mask, stop_id=2):
        batch_size = batch['input_ids'].shape[0]
        counts = action_mask.sum(dim=1)
        if not torch.all(counts == 56):
            raise ValueError(f'Expected 56 action slots per row, got {counts.tolist()}')
        prompt = self.prompt_tensor(batch_size, batch['input_ids'].device)
        actions = batch['input_ids'][action_mask].reshape(batch_size, 56)
        action_labels = batch['labels'][action_mask].reshape(batch_size, 56)
        stop = torch.full((batch_size, 1), stop_id, dtype=prompt.dtype, device=prompt.device)
        result = dict(batch)
        result['input_ids'] = torch.cat((prompt, actions, stop), dim=1)
        result['labels'] = torch.cat((torch.full_like(prompt, -100), action_labels, stop), dim=1)
        result['attention_mask'] = torch.ones_like(result['input_ids'], dtype=torch.bool)
        return result

    def inference_replacement(self, neural_embeddings):
        if neural_embeddings.ndim == 2:
            neural_embeddings = neural_embeddings.unsqueeze(0)
        b, n, d = neural_embeddings.shape
        if n != self.num_slots:
            raise ValueError(f'Expected {self.num_slots} neural slots, got {n}')
        # predict_action treats the trailing stop token as non-action language too.
        replacement = neural_embeddings.new_zeros((b, len(self.ids)+1, d))
        mask = torch.zeros(replacement.shape[:2], dtype=torch.bool, device=replacement.device)
        start = len(self.prefix_ids)
        replacement[:, start:start+n] = neural_embeddings
        mask[:, start:start+n] = True
        return replacement, mask
