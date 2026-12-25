"""Main LaViDa checkpoint loader; original LLaDA branch only."""
import torch
from transformers import AutoTokenizer, AutoConfig, BitsAndBytesConfig
from llava.model.language_model.llava_llada import LlavaLladaForMaskedDiffusion
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.utils import rank0_print
def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", torch_dtype="float16",attn_implementation="sdpa", customized_config=None, overwrite_config=None,resize_embeddings=True, **kwargs):
    kwargs["device_map"] = device_map

    if load_8bit:
        kwargs["load_in_8bit"] = True
    elif load_4bit:
        kwargs["load_in_4bit"] = True
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    elif torch_dtype == "float16":
        kwargs["torch_dtype"] = torch.float16
    elif torch_dtype == "bfloat16":
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError('torch_dtype must be float16 or bfloat16')

    if customized_config is not None:
        kwargs['config'] = customized_config
    kwargs.pop('multimodal', None)
    if model_base is not None or 'llada' not in model_name.lower():
        raise ValueError('This release supports only a complete LaViDa/LLaDA checkpoint.')
    if overwrite_config:
        config = kwargs.get('config') or AutoConfig.from_pretrained(model_path)
        for key, value in overwrite_config.items(): setattr(config, key, value)
        kwargs['config'] = config
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = LlavaLladaForMaskedDiffusion.from_pretrained(model_path, low_cpu_mem_usage=True, attn_implementation='eager', **kwargs)
    is_multimodal = True
    rank0_print(f"Model Class: {model.__class__.__name__}")
    image_processor = None

    if "llava" in model_name.lower() or is_multimodal:

        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        if resize_embeddings:
            model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        # breakpoint()
        if not vision_tower.is_loaded:
            vision_tower.load_model(device_map=device_map)
        if device_map != "auto":
            vision_tower.to(device="cuda", dtype=torch.float16)
        image_processor = vision_tower.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    elif hasattr(model.config, "max_position_embeddings"):
        context_len = model.config.max_position_embeddings
    elif hasattr(model.config, "tokenizer_model_max_length"):
        context_len = model.config.tokenizer_model_max_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
