import torch
import numpy as np
import torch.nn.functional as F
import random
import json
import os
from typing import Optional
from pathlib import Path

from transformers import AutoTokenizer, AutoModel
from gaussian import gaussian_smooth_1d
from stdec_paths import LLADA_MODEL_PATH
import time

# Set this to the absolute JSONL path you want to write.
DECODE_LOG_PATH = Path(os.environ.get("STDEC_DECODE_LOG", "outputs/decode.jsonl"))
# Detailed per-step logging is intentionally disabled for speed evaluation.
# Enabling it adds full-vocabulary top-k work, CUDA-to-CPU synchronization,
# tokenizer decoding, and JSONL writes to the inference critical path.
DECODE_LOG_ENABLED = False
DECODE_LOG_TOKENIZER_NAME = LLADA_MODEL_PATH
DECODE_LOG_TOKENIZER = None


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

def compute_cutoff_thresholds(
    mask_tensor: torch.Tensor,
    *,
    sigma: Optional[float] = 1.0,
    kernel_size: Optional[int] = 5,
    low_conf_threshold: Optional[float] = 0.3,
    high_conf_threshold: Optional[float] = 0.9,
    id_factor: Optional[torch.Tensor] = None,
):
    conf_tensor = torch.where(~mask_tensor, low_conf_threshold, high_conf_threshold)
    spatial_thresholds = gaussian_smooth_1d(conf_tensor, sigma=sigma, kernel_size=kernel_size, preserve_range=True)
    if id_factor is None:
        temporal_relax_factors = torch.ones_like(spatial_thresholds)
    else:
        temporal_relax_factors = id_factor.to(spatial_thresholds.dtype)
    final_thresholds = spatial_thresholds * temporal_relax_factors
    return spatial_thresholds, temporal_relax_factors, final_thresholds


def mask_topk_with_cutoff(
    probs: torch.Tensor,        # (L,) sampled token probability for a single sample
    decoded_n: int,              # number of tokens to select
    *,
    mask_tensor: Optional[torch.Tensor] = None,
    sigma: Optional[float] = 1.0,
    kernel_size: Optional[int] = 5,
    low_conf_threshold: Optional[float] = 0.3,
    high_conf_threshold: Optional[float] = 0.9,
    id_factor: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    decoded_n = int(decoded_n)
    confidence = probs
    spatial_thresholds, temporal_relax_factors, final_thresholds = compute_cutoff_thresholds(
        mask_tensor,
        sigma=sigma,
        kernel_size=kernel_size,
        low_conf_threshold=low_conf_threshold,
        high_conf_threshold=high_conf_threshold,
        id_factor=id_factor,
    )
    mask_sel = confidence >= (final_thresholds - 1e-6)
    select_indices = torch.nonzero(mask_sel, as_tuple=False).squeeze(-1)
    if len(select_indices) < decoded_n:
        select_indices = torch.topk(confidence, k=decoded_n).indices
    
    return select_indices, spatial_thresholds, temporal_relax_factors, final_thresholds


def write_decode_logs(log_path, sample_logs):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(log_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        for sample_log in sample_logs:
            line = json.dumps(sample_log, ensure_ascii=False) + '\n'
            os.write(fd, line.encode('utf-8'))
    finally:
        os.close(fd)


def get_decode_log_tokenizer():
    global DECODE_LOG_TOKENIZER
    if DECODE_LOG_TOKENIZER is None:
        DECODE_LOG_TOKENIZER = AutoTokenizer.from_pretrained(
            DECODE_LOG_TOKENIZER_NAME,
            trust_remote_code=True,
        )
        if DECODE_LOG_TOKENIZER.padding_side != 'left':
            DECODE_LOG_TOKENIZER.padding_side = 'left'
    return DECODE_LOG_TOKENIZER


@ torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False,sigma=1.0,kernel_size=5,low_conf_threshold=0.3,high_conf_threshold=0.9,relax_factor=0.85,
             use_stdec=True):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
        logits_eos_inf: Whether to set the logits of EOS token to -inf. See Appendix B.4 of LLaDA for details
        confidence_eos_eot_inf: Whether to set the confidence of EOS and EoT token to -inf. See Appendix B.4 of LLaDA for details
    '''
    device = model.device
    prompt_len = prompt.shape[1]
    batch_size = prompt.shape[0]
    if DECODE_LOG_ENABLED and use_stdec:
        log_tokenizer = get_decode_log_tokenizer()
        prompt_texts = log_tokenizer.batch_decode(prompt, skip_special_tokens=True)
        sample_logs = [
            {
                'sample_id': sample_id,
                'prompt': prompt_texts[sample_id],
                'steps': [],
            }
            for sample_id in range(batch_size)
        ]
    else:
        sample_logs = None

    x = torch.full((batch_size, prompt_len + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_len] = prompt

    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones((batch_size, gen_length), dtype=attention_mask.dtype, device=device)], dim=-1)

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks
    nfe = 0

    for num_block in range(num_blocks):
        previous_ids = None
        previous_confidence = None
        consistency_count = None
        block_start = prompt_len + num_block * block_length
        block_end = prompt_len + (num_block + 1) * block_length
        block_start_ = num_block * block_length
        block_end_ = (num_block + 1) * block_length
        block_mask_index = (x[:, block_start: block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        for i in range(steps):
            # Early exit check - more efficient
            if not (x[:, block_start: block_end] == mask_id).any():
                break
                
            mask_index = (x == mask_id)
            # This statistic is only needed by the optional decode trace.
            if sample_logs is not None:
                num_masked_before_step = mask_index[:, prompt_len:].sum(dim=1)
            nfe += 1
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits[:, prompt_len:]

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
            
            
            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            probs = F.softmax(logits.float(), dim=-1)
            # Full-vocabulary top-2 is not part of STDec. Compute it only when
            # explicitly collecting the optional per-step decode trace.
            if sample_logs is not None:
                top2_probs, top2_ids = torch.topk(probs, k=2, dim=-1)
                top1_ids = top2_ids[..., 0]
                top1_probs = top2_probs[..., 0]
                runnerup_probs = top2_probs[..., 1]

            if remasking == 'low_confidence':
                x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index[:, prompt_len:], x0, x[:, prompt_len:])
            confidence = torch.where(mask_index[:, prompt_len:], x0_p, -np.inf)

            if not use_stdec:
                for j in range(batch_size):
                    selected = torch.topk(
                        confidence[j, block_start_:block_end_], int(num_transfer_tokens[j, i])
                    ).indices
                    x[j, selected + block_start] = x0[j, selected + block_start_]
                continue

            if previous_ids is not None:
                id_consistency = (previous_ids == x0[:, block_start_: block_end_])
                
                if consistency_count is None:
                    consistency_count = torch.zeros_like(previous_ids, dtype=torch.int32)
                consistency_count = torch.where(id_consistency, consistency_count + 1, 0)
                
                # avg_conf = (previous_confidence + confidence[:, block_start_: block_end_]) * 0.5
                id_high_conf_mask = id_consistency & (previous_confidence >= low_conf_threshold)
                
                id_factor = torch.where((consistency_count >= 2) & id_high_conf_mask, relax_factor, 1.0)
            else:
                consistency_count = None
                id_factor = None

            previous_ids = x0[:, block_start_: block_end_].clone()
            previous_confidence = confidence[:, block_start_: block_end_].clone()
                
            transfer_index = torch.zeros_like(x0, dtype=torch.bool)
            for j in range(batch_size):
                select_index, spatial_thresholds, temporal_relax_factors, final_thresholds = mask_topk_with_cutoff(
                    confidence[j, block_start_: block_end_], 
                    num_transfer_tokens[j, i], 
                    mask_tensor=mask_index[j, block_start: block_end], 
                    sigma=sigma, 
                    kernel_size=kernel_size,
                    low_conf_threshold=low_conf_threshold, 
                    high_conf_threshold=high_conf_threshold, 
                    id_factor=id_factor[j] if id_factor is not None else None
                )
                transfer_index[j, select_index + block_start_] = True
                if sample_logs is not None:
                    if consistency_count is None:
                        step_consistency = torch.zeros_like(spatial_thresholds, dtype=torch.int32)
                    else:
                        step_consistency = consistency_count[j]
                    sample_logs[j]['steps'].append({
                        'step': num_block * steps + i,
                        'num_masked_before_step': int(num_masked_before_step[j].item()),
                        'commit_size': int(select_index.numel()),
                        'commit_positions': (select_index + block_start_).tolist(),
                        'commit_top1_ids': top1_ids[j, block_start_: block_end_][select_index].tolist(),
                        'commit_top1_probs': top1_probs[j, block_start_: block_end_][select_index].tolist(),
                        'commit_runnerup_probs': runnerup_probs[j, block_start_: block_end_][select_index].tolist(),
                        'spatial_thresholds': spatial_thresholds[select_index].tolist(),
                        'temporal_relax_factors': temporal_relax_factors[select_index].tolist(),
                        'final_thresholds': final_thresholds[select_index].tolist(),
                        'temporal_consistency_counts': step_consistency[select_index].tolist(),
                    })
            x[:, prompt_len:][transfer_index] = x0[transfer_index]

    generated = x[:, prompt_len:]
    if sample_logs is not None:
        final_outputs = log_tokenizer.batch_decode(generated, skip_special_tokens=True)
        for sample_id, final_output in enumerate(final_outputs):
            sample_logs[sample_id]['final_output'] = final_output
        write_decode_logs(DECODE_LOG_PATH, sample_logs)

    return generated, nfe


def main():
    set_seed(42)
    device = 'cuda'

    model = AutoModel.from_pretrained(LLADA_MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(LLADA_MODEL_PATH, trust_remote_code=True)

    # The LLaDA architecture theoretically supports both left-padding and right-padding. 
    # However, the sampling code implementation is simpler with left-padding.
    if tokenizer.padding_side != 'left':
        tokenizer.padding_side = 'left'

    # If the padding ID equals the mask ID, you need to modify our generate function to achieve correct inference.
    assert tokenizer.pad_token_id != 126336

    raw_prompts = [ "A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?"]
            #  "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
            #  "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?"]

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    messages = [{"role": "user", "content": prompt} for prompt in raw_prompts]
    prompts = [tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in messages]

    encoded_outputs = tokenizer(
        prompts,
        add_special_tokens=False,
        padding=True,
        return_tensors="pt"
    )
    input_ids = encoded_outputs['input_ids'].to(device)
    attention_mask = encoded_outputs['attention_mask'].to(device)
    time_start = time.time()
    out, nfe = generate(
        model,
        input_ids,
        attention_mask,
        steps=256,
        gen_length=256,
        block_length=32,
        temperature=0.,
        cfg_scale=0.,
        remasking='low_confidence',
    )
    time_end = time.time()
    output = tokenizer.batch_decode(out, skip_special_tokens=True)
    for o in output:
        print(o)
        print('-' * 50)
    print(f"Time: {time_end - time_start:.2f}s | NFE: {nfe}")


if __name__ == '__main__':
    main()

