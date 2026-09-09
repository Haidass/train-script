#!/usr/bin/env python3
"""
Model Architecture Templates
=============================
Named templates for model architectures. Each template defines the full
GPT_ARGS needed by Megatron/MindSpeed-LLM.

To add a new model:
  1. Add an entry to MODEL_TEMPLATES below
  2. The name becomes the --model-preset value
  3. All fields are validated by validators.py automatically

Each template has:
  - name:        short identifier used in CLI/YAML
  - description: human-readable summary
  - source_file: reference to where this architecture is defined (for user to look up)
  - architecture parameters (num_layers, hidden_size, etc.)
"""

# ============================================================
# Model Architecture Templates
# ============================================================
# Convention: hidden_size must be divisible by num_attention_heads.
# For GQA: num_query_groups must divide num_attention_heads evenly.
# ffn_hidden_size is typically 2*hidden_size (SwiGLU) or 4*hidden_size (standard).
# kv_channels = hidden_size // num_attention_heads (usually 64 or 128).

MODEL_TEMPLATES = {
    # ----------------------------------------------------------
    "qwen3-150M": {
        "description": "Qwen3-150M — MiniCPM style, 28L/768H/12H/4GQA",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd_new-150M-05.sh",
        "source_ref": "Based on MiniCPM tokenizer (73440 vocab), Qwen3 architecture spec",
        "num_layers": 28,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "ffn_hidden_size": 1536,       # 2x hidden (SwiGLU)
        "kv_channels": 64,
        "num_query_groups": 4,         # GQA: 4 KV groups for 12 heads
        "max_position_embeddings": 4096,
        "padded_vocab_size": 73440,    # MiniCPM tokenizer
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,          # disable-bias-linear
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-143M": {
        "description": "Qwen3-143M — 30L/576H/9H/3GQA, custom vocab 64k (tokenizer_sp_v3_64k), tied embeddings",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/count_parametres.sh",
        "source_ref": "Custom: hidden=576 heads=9 ffn=1536 GQA=3 layers=30, tie_word_embeddings=True, tokenizer_sp_v3_64k (61120 actual, padded 64000), ~143.1M params",
        "num_layers": 30,
        "hidden_size": 576,
        "num_attention_heads": 9,
        "ffn_hidden_size": 1536,       # ~2.67x hidden (SwiGLU)
        "kv_channels": 64,             # 576 / 9 = 64
        "num_query_groups": 3,         # GQA: 3 KV groups for 9 heads (9/3=3)
        "max_position_embeddings": 4096,
        "padded_vocab_size": 64000,    # tokenizer_sp_v3_64k (actual 61120, padded)
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-0.6B": {
        "description": "Qwen3-0.6B — 28L/1024H/16H/8GQA, standard Qwen3",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/pretrain_qwen3_0point6b_4K_ptd.sh",
        "source_ref": "Standard Qwen3 0.6B architecture",
        "num_layers": 28,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "ffn_hidden_size": 3072,       # 3x hidden (SwiGLU variant)
        "kv_channels": 64,
        "num_query_groups": 8,         # GQA: 8 KV groups for 16 heads
        "max_position_embeddings": 4096,
        "padded_vocab_size": 151936,   # Qwen3 tokenizer
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-1.7B": {
        "description": "Qwen3-1.7B — 28L/2048H/16H/8GQA",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/pretrain_qwen3_1point7b_4K_ptd.sh",
        "source_ref": "Standard Qwen3 1.7B architecture",
        "num_layers": 28,
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "ffn_hidden_size": 6144,
        "kv_channels": 128,
        "num_query_groups": 8,
        "max_position_embeddings": 4096,
        "padded_vocab_size": 151936,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-4B": {
        "description": "Qwen3-4B — 36L/2560H/32H/8GQA",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/pretrain_qwen3_4b_4K_ptd_new.sh",
        "source_ref": "Standard Qwen3 4B architecture",
        "num_layers": 36,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "ffn_hidden_size": 9728,
        "kv_channels": 80,
        "num_query_groups": 8,
        "max_position_embeddings": 4096,
        "padded_vocab_size": 151936,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-8B": {
        "description": "Qwen3-8B — 40L/4096H/32H/8GQA",
        "source_file": "MindSpeed-LLM-v2.3.0/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh",
        "source_ref": "Standard Qwen3 8B architecture",
        "num_layers": 40,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "ffn_hidden_size": 12288,
        "kv_channels": 128,
        "num_query_groups": 8,
        "max_position_embeddings": 4096,
        "padded_vocab_size": 151936,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-56M": {
        "description": "Qwen3-56M — 20L/384H/6H/2GQA, custom vocab 64k, tied embeddings",
        "source_file": "Custom config based on Qwen3 architecture",
        "source_ref": "Custom: hidden=384 heads=6 ffn=1024 GQA=2 layers=20, tie_word_embeddings=True, head_dim=64, vocab=64000, ~56M params",
        "num_layers": 20,
        "hidden_size": 384,
        "num_attention_heads": 6,
        "ffn_hidden_size": 1024,       # ~2.67x hidden (SwiGLU)
        "kv_channels": 64,             # 384 / 6 = 64 (head_dim)
        "num_query_groups": 2,         # GQA: 2 KV groups for 6 heads (6/2=3)
        "max_position_embeddings": 4096,
        "padded_vocab_size": 64000,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-263M": {
        "description": "Qwen3-263M — 34L/768H/12H/4GQA, custom vocab 64k, tied embeddings",
        "source_file": "Custom config based on Qwen3 architecture",
        "source_ref": "Custom: hidden=768 heads=12 ffn=2048 GQA=4 layers=34, tie_word_embeddings=True, head_dim=64, vocab=64000, ~263M params",
        "num_layers": 34,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "ffn_hidden_size": 2048,       # ~2.67x hidden (SwiGLU)
        "kv_channels": 64,             # 768 / 12 = 64 (head_dim)
        "num_query_groups": 4,         # GQA: 4 KV groups for 12 heads (12/4=3)
        "max_position_embeddings": 4096,
        "padded_vocab_size": 64000,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-469M": {
        "description": "Qwen3-469M — 28L/1152H/18H/6GQA, custom vocab 64k, tied embeddings",
        "source_file": "Custom config based on Qwen3 architecture",
        "source_ref": "Custom: hidden=1152 heads=18 ffn=3072 GQA=6 layers=28, tie_word_embeddings=True, head_dim=64, vocab=64000, ~470M params",
        "num_layers": 28,
        "hidden_size": 1152,
        "num_attention_heads": 18,
        "ffn_hidden_size": 3072,       # ~2.67x hidden (SwiGLU)
        "kv_channels": 64,             # 1152 / 18 = 64 (head_dim)
        "num_query_groups": 6,         # GQA: 6 KV groups for 18 heads (18/6=3, 3:1)
        "max_position_embeddings": 4096,
        "padded_vocab_size": 64000,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
    # ----------------------------------------------------------
    "qwen3-803M": {
        "description": "Qwen3-803M — 28L/1536H/24H/8GQA, custom vocab 64k, tied embeddings",
        "source_file": "Custom config based on Qwen3 architecture",
        "source_ref": "Custom: hidden=1536 heads=24 ffn=4096 GQA=8 layers=28, tie_word_embeddings=True, head_dim=64, vocab=64000, ~803M params",
        "num_layers": 28,
        "hidden_size": 1536,
        "num_attention_heads": 24,
        "ffn_hidden_size": 4096,       # ~2.67x hidden (SwiGLU)
        "kv_channels": 64,             # 1536 / 24 = 64 (head_dim)
        "num_query_groups": 8,         # GQA: 8 KV groups for 24 heads (24/8=3, 3:1)
        "max_position_embeddings": 4096,
        "padded_vocab_size": 64000,
        "rotary_base": 100000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
        "tokenizer_type": "PretrainedFromHF",
        "normalization": "RMSNorm",
        "position_embedding_type": "rope",
        "activation": "swiglu",
        "bias_linear": False,
        "qk_layernorm": True,
        "attention_softmax_in_fp32": True,
    },
}


def list_templates():
    """Print all available model templates."""
    print("\nModel Architecture Templates:")
    print("=" * 100)
    for name, t in MODEL_TEMPLATES.items():
        params = f"{t['num_layers']}L/{t['hidden_size']}H/{t['num_attention_heads']}H/{t['num_query_groups']}GQA"
        vocab = f"vocab={t['padded_vocab_size']}"
        print(f"  {name:<16} {t['description']}")
        print(f"  {'':16} {params}  {vocab}  ffn={t['ffn_hidden_size']}")
        print(f"  {'':16} source: {t['source_file']}")
        print()
    return list(MODEL_TEMPLATES.keys())


def get_template(name):
    """Get a model template by name. Returns dict or None."""
    return MODEL_TEMPLATES.get(name)


def estimate_param_count(template):
    """Estimate parameter count (in millions) for a model template.
    Uses the same formula as theoretical_memory_usage.py / count_parametres.sh.
    Assumes tied embeddings (tie_word_embeddings=True, the Megatron default)."""
    H = template["hidden_size"]
    L = template["num_layers"]
    A = template["num_attention_heads"]
    G = template["num_query_groups"]
    KV = template.get("kv_channels", H // A)
    F = template["ffn_hidden_size"]
    V = template["padded_vocab_size"]
    swiglu = template.get("activation", "swiglu") == "swiglu"

    # Query projection size and ratio
    query_proj_size = KV * A
    query_proj_ratio = query_proj_size / H

    # Self-attention term (QKVO projections)
    self_attn_term = 2 * H * H * (1 + G / A) * query_proj_ratio

    # Per-layer: MLP (gated=3/2 for swiglu, else 1) + 2 layernorms + attention
    gated_mult = 3 / 2 if swiglu else 1
    per_layer = 2 * H * (F * gated_mult + 2) + self_attn_term

    # Transformer block + final layernorm
    transformer_block = per_layer * L + 2 * H

    # Tied embeddings (embedding and output share weights)
    embedding = H * V

    total = transformer_block + embedding
    return total / 1e6
