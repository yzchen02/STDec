# Optional architecture imports are lazy in the inference release.
def _load_optional_class(module, name):
    from importlib import import_module
    return getattr(import_module('.' + module, __package__), name)

import os

def build_vision_tower(vision_tower_cfg, **kwargs):
    vision_tower = getattr(vision_tower_cfg, 'mm_vision_tower', getattr(vision_tower_cfg, 'vision_tower', None))
    is_absolute_path_exists = os.path.exists(vision_tower)
    use_s2 = getattr(vision_tower_cfg, 's2', False)
    if vision_tower.startswith('openai') or 'metaclip' in vision_tower:
        if use_s2:
            return _load_optional_class('clip_encoder', 'CLIPVisionTowerS2')(vision_tower, args=vision_tower_cfg, **kwargs)
        else:
            return _load_optional_class('clip_encoder', 'CLIPVisionTower')(vision_tower, args=vision_tower_cfg, **kwargs)
    elif 'siglip' in vision_tower:
        return _load_optional_class('siglip_encoder', 'SigLipVisionTower')(vision_tower, vision_tower_cfg=vision_tower_cfg, **kwargs)
    elif vision_tower.startswith('hf:'):
        return _load_optional_class('hf_vision', 'HFVisionTower')(vision_tower, args=vision_tower_cfg, **kwargs)
    elif vision_tower in ['imagebind_huge']:
        return _load_optional_class('imagebind', 'ImageBindWrapper')(vision_tower, args=vision_tower_cfg, **kwargs)
    elif vision_tower.startswith('open_clip_hub'):
        return _load_optional_class('open_clip_encoder', 'OpenCLIPVisionTower')(vision_tower, args=vision_tower_cfg, **kwargs)
    elif 'mlcd-vit-bigG-patch14' in vision_tower:
        if use_s2:
            return _load_optional_class('mlcd_encoder', 'MLCDVisionTowerS2')(vision_tower, args=vision_tower_cfg, **kwargs)
        else:
            return _load_optional_class('mlcd_encoder', 'MLCDVisionTower')(vision_tower, args=vision_tower_cfg, **kwargs)
    raise ValueError(f'Unknown vision tower: {vision_tower}')
