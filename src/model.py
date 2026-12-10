import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================
# GPT Configuration
# =====================================


@dataclass
class GPTConfig:
    """Configuration for the GPT language model."""

    vocab_size: int = 32000
    block_size: int = 256
    n_embd: int = 512
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1
    bias: bool = True
    norm_type: str = "layernorm"  # "layernorm" | "rmsnorm"
    ffn_type: str = "gelu"        # "gelu" | "swiglu"
    use_rope: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {self.n_embd}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.norm_type not in ("layernorm", "rmsnorm"):
            raise ValueError(
                f"norm_type must be 'layernorm' or 'rmsnorm', got {self.norm_type!r}"
            )
        if self.ffn_type not in ("gelu", "swiglu"):
            raise ValueError(
                f"ffn_type must be 'gelu' or 'swiglu', got {self.ffn_type!r}"
            )
        if self.use_rope and (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("head_dim must be even when use_rope=True")


# =====================================
# Normalization & Rotary Embeddings
# =====================================


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm + self.eps).to(dtype=x.dtype)
        return x_normed * self.weight


def build_norm(config: GPTConfig) -> nn.Module:
    """Create the configured normalization layer."""
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.n_embd)
    return nn.LayerNorm(config.n_embd, bias=config.bias)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary embeddings to a tensor of shape (B, n_head, T, head_dim)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


# =====================================
# Causal Self Attention
# =====================================


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE and KV caching."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.use_rope = config.use_rope

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.proj._is_residual_proj = True

        self.attn_dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope and rope_cos_sin is not None:
            cos, sin = rope_cos_sin
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_kv = (k, v) if use_cache else None

        dropout_p = self.attn_dropout if self.training else 0.0

        if attn_mask is not None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
            )
        elif past_kv is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p
            )
        elif T == 1:
            # Single new query token attends to all cached + current keys.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=False, dropout_p=dropout_p
            )
        else:
            total_len = k.size(2)
            past_len = total_len - T
            causal_mask = torch.ones(
                (T, total_len), dtype=torch.bool, device=q.device
            ).tril(diagonal=past_len)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=dropout_p
            )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y, present_kv


# =====================================
# Feed Forward
# =====================================


class FeedForward(nn.Module):
    """Standard GPT GELU feed-forward network."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        out_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        out_proj._is_residual_proj = True
        self.network = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            out_proj,
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network (8/3 * d_model hidden size rounded to 64)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = int(2 * (4 * config.n_embd) / 3)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.w_gate_up = nn.Linear(config.n_embd, 2 * hidden_dim, bias=config.bias)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.w_down._is_residual_proj = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


def build_feed_forward(config: GPTConfig) -> nn.Module:
    """Create the configured feed-forward network."""
    if config.ffn_type == "swiglu":
        return SwiGLUFeedForward(config)
    return FeedForward(config)


# =====================================
# Transformer Block
# =====================================


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = build_norm(config)
        self.attention = CausalSelfAttention(config)
        self.ln2 = build_norm(config)
        self.feed_forward = build_feed_forward(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attention(
            self.ln1(x),
            past_kv=past_kv,
            use_cache=use_cache,
            rope_cos_sin=rope_cos_sin,
            attn_mask=attn_mask,
        )
        x = x + attn_out
        x = x + self.feed_forward(self.ln2(x))
        return x, present_kv


# =====================================
# GPT Language Model
# =====================================


class GPT(nn.Module):
    """Decoder-only Transformer language model with weight tying and KV-cache support."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = (
            None
            if config.use_rope
            else nn.Embedding(config.block_size, config.n_embd)
        )
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.final_norm = build_norm(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        # Scale residual output projections per GPT-2 initialization.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for module in self.modules():
            if getattr(module, "_is_residual_proj", False):
                nn.init.normal_(module.weight, mean=0.0, std=residual_std)

        # Weight tying after init so the shared tensor is initialized once.
        self.lm_head.weight = self.token_embedding.weight

        if config.use_rope:
            head_dim = config.n_embd // config.n_head
            cos, sin = build_rope_cache(
                config.block_size, head_dim, device=torch.device("cpu")
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return parameter count (optionally excluding position embeddings)."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and self.position_embedding is not None:
            n_params -= self.position_embedding.weight.numel()
        return n_params

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float] = (0.9, 0.95),
        device_type: str = "cpu",
    ) -> torch.optim.AdamW:
        """Create AdamW optimizer with weight decay applied only to 2D+ tensors."""
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        use_fused = (
            device_type == "cuda"
            and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
        )
        extra_args = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        ignore_index: int = -100,
        only_last_logit: bool = False,
        eos_token_id: Optional[int] = None,
    ):
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D input (B, T), got shape {tuple(idx.shape)}")

        B, T = idx.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0

        if past_len + T > self.config.block_size:
            raise ValueError(
                f"Sequence length ({past_len + T}) exceeds block_size ({self.config.block_size})"
            )

        x = self.token_embedding(idx)

        rope_cos_sin = None
        if self.config.use_rope:
            rope_cos_sin = (
                self.rope_cos[past_len : past_len + T],
                self.rope_sin[past_len : past_len + T],
            )
        else:
            positions = torch.arange(
                past_len, past_len + T, device=idx.device, dtype=torch.long
            )
            x = x + self.position_embedding(positions)

        x = self.dropout(x)

        attn_mask = None
        if eos_token_id is not None and past_key_values is None:
            is_eos = idx == eos_token_id
            after_eos = F.pad(is_eos[:, :-1], (1, 0), value=False)
            doc_ids = torch.cumsum(after_eos, dim=1)
            causal = torch.ones((T, T), dtype=torch.bool, device=idx.device).tril()
            same_doc = doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)
            attn_mask = (causal.unsqueeze(0) & same_doc).unsqueeze(1)

        present_key_values = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_key_values[i] if past_key_values is not None else None
            x, layer_present = block(
                x,
                past_kv=layer_past,
                use_cache=use_cache,
                rope_cos_sin=rope_cos_sin,
                attn_mask=attn_mask,
            )
            if use_cache:
                present_key_values.append(layer_present)

        x = self.final_norm(x)

        if only_last_logit and targets is None:
            logits = self.lm_head(x[:, [-1], :])
        else:
            logits = self.lm_head(x)

        loss = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
                )
            loss_targets = (
                targets.masked_fill(idx == eos_token_id, ignore_index)
                if eos_token_id is not None
                else targets
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                loss_targets.reshape(-1),
                ignore_index=ignore_index,
            )

        if use_cache:
            return logits, loss, present_key_values
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        min_new_tokens: int = 0,
    ) -> torch.Tensor:
        """Autoregressively generate tokens using KV caching."""
        was_training = self.training
        self.eval()

        try:
            if idx.size(1) == 0:
                raise ValueError("Cannot generate from an empty prompt.")

            # Trim initial prompt if it exceeds block_size.
            if idx.size(1) > self.config.block_size:
                idx = idx[:, -self.config.block_size :]

            past_key_values = None
            generated_count = 0

            for step in range(max_new_tokens):
                if past_key_values is None:
                    idx_input = idx
                else:
                    # Slide window if KV cache reaches block_size.
                    if past_key_values[0][0].size(2) >= self.config.block_size:
                        past_key_values = None
                        idx_input = idx[:, -self.config.block_size :]
                    else:
                        idx_input = idx[:, -1:]

                logits, _, past_key_values = self(
                    idx_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                    only_last_logit=True,
                )
                logits = logits[:, -1, :]

                if repetition_penalty != 1.0:
                    for b in range(idx.size(0)):
                        seen = torch.unique(idx[b])
                        scores = logits[b, seen]
                        logits[b, seen] = torch.where(
                            scores > 0,
                            scores / repetition_penalty,
                            scores * repetition_penalty,
                        )

                if eos_token_id is not None and generated_count < min_new_tokens:
                    logits[:, eos_token_id] = float("-inf")

                if temperature <= 0.0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature

                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        values, _ = torch.topk(logits, k)
                        logits[logits < values[:, [-1]]] = float("-inf")

                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            logits, descending=True
                        )
                        cumulative_probs = torch.cumsum(
                            F.softmax(sorted_logits, dim=-1), dim=-1
                        )
                        sorted_mask = cumulative_probs > top_p
                        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                        sorted_mask[..., 0] = False
                        indices_to_remove = sorted_mask.scatter(
                            1, sorted_indices, sorted_mask
                        )
                        logits[indices_to_remove] = float("-inf")

                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if (
                    eos_token_id is not None
                    and generated_count >= min_new_tokens
                    and idx.size(0) == 1
                    and next_token.item() == eos_token_id
                ):
                    break

                idx = torch.cat((idx, next_token), dim=1)
                generated_count += 1

            return idx
        finally:
            if was_training:
                self.train()
