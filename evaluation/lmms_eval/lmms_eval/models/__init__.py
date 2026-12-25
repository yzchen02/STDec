import importlib
AVAILABLE_MODELS = {'llava_llada': 'Llava_Llada'}
def get_model(model_name):
    if model_name not in AVAILABLE_MODELS:
        raise ValueError('This release only supports llava_llada')
    return getattr(importlib.import_module('lmms_eval.models.llava_llada'), 'Llava_Llada')
