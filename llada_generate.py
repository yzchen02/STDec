#!/usr/bin/env python3
"""Standalone LLaDA-8B-Instruct generation demo with STDec."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "models"))

import torch
from transformers import AutoModel, AutoTokenizer

from llada.generate import generate, set_seed
from stdec_metrics import GenerationTimer
from stdec_paths import LLADA_MODEL_PATH

DEFAULT_PROMPT = (
    "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers "
    "per hour. How many kilometers can she run in 8 hours?"
)


def default_model_path() -> str:
    local_dir = Path(LLADA_MODEL_PATH)
    if (local_dir / "config.json").is_file():
        return str(local_dir)
    return "GSAI-ML/LLaDA-8B-Instruct"


def count_decoded_tokens(generated: torch.Tensor, eos_id, pad_id) -> int:
    eos_ids = set(eos_id if isinstance(eos_id, (list, tuple)) else [eos_id])
    count = 0
    for token in generated[0].tolist():
        if token in eos_ids:
            break
        if token != pad_id:
            count += 1
    return count


def run_once(model, tokenizer, input_ids, attention_mask, args, use_stdec: bool):
    set_seed(args.seed)
    with GenerationTimer(model.device) as timer:
        generated, nfe = generate(
            model,
            input_ids,
            attention_mask=attention_mask,
            steps=args.steps,
            gen_length=args.gen_length,
            block_length=args.block_length,
            temperature=args.temperature,
            cfg_scale=args.cfg_scale,
            remasking=args.remasking,
            sigma=args.sigma,
            kernel_size=args.kernel_size,
            low_conf_threshold=args.low_conf_threshold,
            high_conf_threshold=args.high_conf_threshold,
            relax_factor=args.relax_factor,
            use_stdec=use_stdec,
        )
    text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    decoded = count_decoded_tokens(generated, tokenizer.eos_token_id, tokenizer.pad_token_id)
    tps = args.gen_length / timer.seconds if timer.seconds > 0 else 0.0
    tpf = args.gen_length / nfe if nfe > 0 else 0.0
    return {
        "method": "stdec" if use_stdec else "baseline",
        "text": text,
        "seconds": timer.seconds,
        "nfe": nfe,
        "decoded": decoded,
        "tps": tps,
        "tpf": tpf,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=str, default=default_model_path(),
                        help="Local checkpoint directory or Hugging Face repo ID.")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT,
                        help="Input user prompt.")
    parser.add_argument("--method", choices=["stdec", "baseline", "compare"], default="stdec",
                        help="Decoding method: stdec (default), baseline, or compare both.")
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cfg-scale", type=float, default=0.0)
    parser.add_argument("--remasking", choices=["low_confidence", "random"], default="low_confidence")
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--low-conf-threshold", type=float, default=0.3)
    parser.add_argument("--high-conf-threshold", type=float, default=0.9)
    parser.add_argument("--relax-factor", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.gen_length < 1 or args.steps < 1 or args.block_length < 1:
        parser.error("--gen-length, --steps, and --block-length must be positive.")
    if args.gen_length % args.block_length != 0:
        parser.error("--gen-length must be divisible by --block-length.")
    if args.steps % (args.gen_length // args.block_length) != 0:
        parser.error("--steps must be divisible by the number of blocks (gen_length // block_length).")
    return args


def main():
    args = parse_args()
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    assert tokenizer.pad_token_id != 126336, "pad_token_id must differ from LLaDA [MASK] token id (126336)."

    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(args.device).eval()

    messages = [{"role": "user", "content": args.prompt}]
    chat_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    encoded = tokenizer([chat_prompt], add_special_tokens=False, padding=True, return_tensors="pt")
    input_ids = encoded["input_ids"].to(args.device)
    attention_mask = encoded["attention_mask"].to(args.device)

    methods = [False, True] if args.method == "compare" else [args.method == "stdec"]
    results = []
    for use_stdec in methods:
        res = run_once(model, tokenizer, input_ids, attention_mask, args, use_stdec=use_stdec)
        results.append(res)
        print(f"=== {res['method'].upper()} ===")
        print(res["text"])
        print("-" * 60)
        print(
            f"Time: {res['seconds']:.2f}s | NFE: {res['nfe']} | "
            f"TPS: {res['tps']:.2f} tokens/s | TPF: {res['tpf']:.2f} tokens/forward | "
            f"Decoded tokens: {res['decoded']}"
        )
        print()

    if len(results) == 2:
        base, stdec = results
        speedup = base["seconds"] / stdec["seconds"] if stdec["seconds"] > 0 else 0.0
        nfe_ratio = base["nfe"] / stdec["nfe"] if stdec["nfe"] > 0 else 0.0
        print(f"Speedup (STDec vs Baseline): {speedup:.2f}x | NFE reduction: {nfe_ratio:.2f}x")


if __name__ == "__main__":
    main()
