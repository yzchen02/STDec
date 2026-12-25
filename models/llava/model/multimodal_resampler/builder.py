# Optional architecture imports are lazy in the inference release.
def _load_optional_class(module, name):
    from importlib import import_module
    return getattr(import_module('.' + module, __package__), name)

import torch

class IdentityMap(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x

    @property
    def config(self):
        return {'mm_resampler_type': None}

def build_vision_resampler(model_args, delay_load=False, **kwargs):
    resampler_type = getattr(model_args, 'mm_resampler_type', None)
    if resampler_type == 'masked_drop':
        return _load_optional_class('masked_drop', 'MaskedDrop')(model_args)
    elif resampler_type == 'spatial_pool':
        return _load_optional_class('spatial_pool', 'SpatialPool')(model_args, **kwargs)
    elif resampler_type == 'perceiver':
        return _load_optional_class('perceiver', 'PerceiverResampler')(model_args, **kwargs)
    elif resampler_type == 'qformer':
        return _load_optional_class('qformer', 'Qformer')(model_args, **kwargs)
    elif resampler_type is None:
        return IdentityMap()
    raise ValueError(f'Unknown resampler type: {resampler_type}')
