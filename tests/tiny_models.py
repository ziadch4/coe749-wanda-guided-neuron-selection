"""Tiny random Llama / Qwen2 models for offline CPU tests."""
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config


def tiny_model(kind: str = "llama", m: int = 40, layers: int = 3, seed: int = 0):
    torch.manual_seed(seed)
    common = dict(vocab_size=128, hidden_size=32, intermediate_size=m,
                  num_hidden_layers=layers, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=256)
    cfg = LlamaConfig(**common) if kind == "llama" else Qwen2Config(**common)
    model = AutoModelForCausalLM.from_config(cfg).float().eval()
    model.config.use_cache = False
    return model


class TinyTok:
    """Just enough tokenizer for save_pretrained() in tests."""
    name_or_path = "tiny"

    def save_pretrained(self, path):
        pass

    def __len__(self):
        return 128
