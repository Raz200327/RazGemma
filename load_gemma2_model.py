"""Load google/gemma-2-2b directly into the Gemma2 class in your models.py.

Run from your RazGemma folder:
    python3 -m pip install -U huggingface_hub safetensors tokenizers numpy python-dotenv
    hf auth login
    python3 load_gemma2.py
    python3 load_gemma2.py --device cpu --dtype float32 --save razgemma.pt

Accept access at https://huggingface.co/google/gemma-2-2b first. HF_TOKEN in
.env also works. The Hub caches the original files. --save is an optional,
additional PyTorch state_dict in the selected precision, including buffers.

From Python:
    from load_gemma2 import load_gemma2
    model = load_gemma2()  # your models.Gemma2, ready for inference

The import of models.py skips its guarded main loop. This loader expects the
original, unmodified 26-block class with separate q and combined kv projections.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
from safetensors import safe_open

REPO = "google/gemma-2-2b-it"


def checkpoint_folder(local_dir=None, offline=False):
    """Fetch only the official model, index, configuration and fast tokenizer."""
    if local_dir is not None:
        return Path(local_dir).expanduser()
    try:
        return Path(snapshot_download(
            repo_id=REPO,
            token=os.getenv("HF_TOKEN") or None,  # falls back to the Hub login
            allow_patterns=["config.json", "tokenizer.json",
                            "model*.safetensors", "model.safetensors.index.json"],
            local_files_only=offline,
            max_workers=2,
        ))
    except GatedRepoError as exc:
        raise RuntimeError(
            f"Accept access at https://huggingface.co/{REPO} and use "
            "'hf auth login' or HF_TOKEN in .env for the same account."
        ) from exc


def check_config(hf, cfg):
    expected = {
        "model_type": "gemma2", "num_hidden_layers": 26,
        "hidden_size": cfg["n_emb"], "intermediate_size": cfg["n_ffn"],
        "num_attention_heads": 8, "num_key_value_heads": 4,
        "head_dim": cfg["head_dim"], "vocab_size": cfg["vocab_size"],
        "sliding_window": cfg["sliding_window"],
    }
    for name, value in expected.items():
        if hf.get(name) != value:
            raise ValueError(f"Expected {name}={value}, got {hf.get(name)!r}")
    if cfg["n_query"] != 8 * cfg["head_dim"] or cfg["n_key_val"] != 8 * cfg["head_dim"]:
        raise ValueError("Expected 8 Q heads and 4 K + 4 V heads.")
    if cfg["context_len"] > hf["max_position_embeddings"]:
        raise ValueError("context_len exceeds the pretrained context size.")
    for name, value in {"tie_word_embeddings": True, "rms_norm_eps": 1e-6,
                        "rope_theta": 10000, "query_pre_attn_scalar": cfg["head_dim"],
                        "attn_logit_softcapping": 50, "final_logit_softcapping": 30}.items():
        if hf.get(name, value) != value:
            raise ValueError(f"Incompatible {name}={hf[name]!r}")


def weight_map(n_layers):
    """Hugging Face name -> (RazGemma parameter name, optional half of KV)."""
    mapping = {
        "model.embed_tokens.weight": ("emb.emb.weight", None),
        "model.norm.weight": ("rms.weight", None),
    }
    for i in range(n_layers):
        src, dst = f"model.layers.{i}.", f"blocks.{i}."
        names = {
            "self_attn.q_proj": "attention.q",
            "self_attn.o_proj": "attention.out",
            "input_layernorm": "rms1",
            "post_attention_layernorm": "rms2",
            "pre_feedforward_layernorm": "rms3",
            "post_feedforward_layernorm": "rms4",
            "mlp.gate_proj": "mlp.gate_proj",
            "mlp.up_proj": "mlp.up_proj",
            "mlp.down_proj": "mlp.down_proj",
        }
        for source, target in names.items():
            mapping[src + source + ".weight"] = (dst + target + ".weight", None)

        # Your forward() splits the output features into K, then V. Linear
        # weights store those features on axis 0. Fill each half directly,
        # equivalent to torch.cat([W_k, W_v], dim=0), even across shards.
        mapping[src + "self_attn.k_proj.weight"] = (dst + "attention.kv.weight", 0)
        mapping[src + "self_attn.v_proj.weight"] = (dst + "attention.kv.weight", 1)
    return mapping


def allocate_model(cfg, device, dtype, model_class):
    """Create the parameter shapes without initialising 2.6B random weights."""
    # models.py explicitly moves its positions to config['device'].
    build_cfg = dict(cfg, device="meta")
    with torch.device("meta"):
        model = model_class(build_cfg)
    build_cfg["device"] = str(device)
    model.to(dtype=dtype).to_empty(device=device)

    # to_empty allocates storage for buffers too. Rebuild every one of them.
    # Construct the masks once on CPU, avoiding an 8192 x 8192 int64 difference.
    length = cfg["context_len"]
    model.positions = torch.arange(length, device=device)
    causal = torch.ones(length, length, dtype=torch.bool, device="cpu").tril_()
    local = causal.triu(1 - cfg["sliding_window"])
    model.allowed_odd = causal.to(device)
    model.allowed_even = local.to(device)

    # The attention modules in models.py hold plain references to the parent
    # buffers. Rebind those references after device placement. Keep RoPE FP32.
    dim = cfg["head_dim"]
    freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device="cpu").float() / dim))
    freq = freq.to(device)
    for i, block in enumerate(model.blocks):
        attn = block.attention
        attn.positions = model.positions
        attn.allowed = model.allowed_even if i % 2 == 0 else model.allowed_odd
        attn.rope_emb.inv_freq = freq
        attn.rope_emb.device = str(device)
    return model


def shard_plan(folder, mapping):
    index = folder / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        missing = mapping.keys() - files.keys()
        if missing:
            raise ValueError(f"Missing tensors in index: {sorted(missing)[:5]}")
        plan = {}
        for key in mapping:
            name = files[key]
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name: {name!r}")
            plan.setdefault(folder / name, []).append(key)
    else:
        plan = {folder / "model.safetensors": list(mapping)}
    for path in plan:
        if not path.is_file():
            raise FileNotFoundError(f"Missing weights: {path}")
    return plan


@torch.no_grad()
def copy_weights(model, mapping, plan):
    params = dict(model.named_parameters())
    targets = {name for name, _ in mapping.values()}
    if targets != params.keys():
        raise ValueError(f"Parameter names differ: {sorted(targets ^ params.keys())[:5]}")
    loaded = set()
    for path, keys in sorted(plan.items()):
        print(f"Loading {path.name} …", flush=True)
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for key in keys:
                target, half = mapping[key]
                dest = params[target]
                if half is not None:
                    dest = dest.chunk(2, dim=0)[half]
                source = shard.get_slice(key)
                if tuple(source.get_shape()) != tuple(dest.shape):
                    raise ValueError(f"{key}: {source.get_shape()} vs {tuple(dest.shape)}")
                # Small row slices keep the temporary embedding copy bounded.
                for start in range(0, dest.shape[0], 4096):
                    rows = slice(start, min(start + 4096, dest.shape[0]))
                    chunk = source[rows]
                    if not chunk.is_floating_point():
                        raise ValueError(f"Expected floating-point weights for {key}")
                    dest[rows].copy_(chunk.to(dtype=dest.dtype))
                loaded.add(key)
    if loaded != mapping.keys():
        raise RuntimeError("Incomplete checkpoint. Refusing to return unfilled weights.")
    # No lm_head copy: models.py reuses emb.emb.weight in F.linear.
    print(f"Loaded {len(loaded)} source tensors into {len(params)} parameters "
          f"({sum(p.numel() for p in params.values()):,} values).")


def load_gemma2(model_class, config, device=None, dtype=None, *, local_dir=None, offline=False):
    """Return your Gemma2 model. Choose the final device here, before loading."""
    folder = checkpoint_folder(local_dir, offline)
    hf = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    check_config(hf, config)
    mapping = weight_map(hf["num_hidden_layers"])
    plan = shard_plan(folder, mapping)
    device = torch.device(device or config["device"])
    if dtype is None:
        dtype = torch.float32 if device.type == "cpu" else torch.float16
    if dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise ValueError("Choose float16, float32 or bfloat16.")
    print(f"Loading into RazGemma on {device} in {dtype}.", flush=True)
    model = allocate_model(config, device, dtype, model_class)
    copy_weights(model, mapping, plan)
    return model.eval()


@torch.inference_mode()
def test_model(model, folder, prompt, steps, config):
    """Small greedy continuation. Your model recomputes the prompt each step."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    # Tokenizers 1.x keeps encode/decode on the compiled tokenizer.
    # In 0.x the object returned by from_file already provides both.
    if hasattr(tok, "compile"):
        tok = tok.compile()
    hf = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    ids = [hf["bos_token_id"]] + list(tok.encode(prompt, add_special_tokens=False).ids)
    if len(ids) + steps - 1 > config["context_len"]:
        raise ValueError("Prompt and continuation exceed context_len.")
    for _ in range(steps):
        x = torch.tensor([ids], device=model.positions.device, dtype=torch.long)
        scores = model(x)[0, -1]
        if scores.shape != (config["vocab_size"],) or not torch.isfinite(scores).all().item():
            raise RuntimeError("Invalid logits. Try --device cpu --dtype float32.")
        token = scores.argmax().item()
        del scores
        ids.append(token)
        print(tok.decode([token], skip_special_tokens=True), end="")
        if token == hf.get("eos_token_id", 1):
            break
    print("Greedy sample:", tok.decode(ids, skip_special_tokens=True))


def main():
    parser = argparse.ArgumentParser(description="Load Google's Gemma 2 2B into models.Gemma2")
    parser.add_argument("--device", help="mps, cpu or cuda (default: models.config)")
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"],
                        help="Default: float32 on CPU, float16 on accelerators")
    parser.add_argument("--local-dir", type=Path, help="Existing Hugging Face checkpoint folder")
    parser.add_argument("--offline", action="store_true", help="Only use cached files")
    parser.add_argument("--save", type=Path, help="Optional new .pt file for model.state_dict()")
    parser.add_argument("--prompt", default="Hi. there")
    parser.add_argument("--tokens", type=int, default=8, help="Greedy sample length, 0 to skip")
    args = parser.parse_args()
    if args.tokens < 0:
        parser.error("--tokens must be nonnegative")
    if args.save and args.save.exists():
        parser.error(f"File already exists: {args.save}. Choose a new name.")
    folder = checkpoint_folder(args.local_dir, args.offline)
    dtype = getattr(torch, args.dtype) if args.dtype else None
    model = load_gemma2(args.device, dtype, local_dir=folder)
    if args.tokens:
        test_model(model, folder, args.prompt, args.tokens)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("xb") as output:
            torch.save(model.state_dict(), output)
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
