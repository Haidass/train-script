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
        "rotary_base": 1000000,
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
        "rotary_base": 1000000,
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
        "rotary_base": 1000000,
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
        "rotary_base": 1000000,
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
        "rotary_base": 1000000,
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
    Uses simplified formula: P ≈ 12 * H * L * (H + F + V/L)
    where H=hidden, L=layers, F=ffn, V=vocab."""
    H = template["hidden_size"]
    L = template["num_layers"]
    F = template["ffn_hidden_size"]
    V = template["padded_vocab_size"]
    # Embedding + output
    embed = 2 * V * H
    # Per-layer: attention (4*H^2 for MHA, less for GQA) + FFN (3*H*F for SwiGLU)
    gqa_ratio = template["num_query_groups"] / template["num_attention_heads"]
    attn = L * (H * H * (1 + gqa_ratio) + 2 * H * template["kv_channels"] * template["num_query_groups"])
    ffn = L * 3 * H * F
    total = embed + attn + ffn
    return total / 1e6
