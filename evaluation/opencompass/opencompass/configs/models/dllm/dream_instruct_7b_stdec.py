from opencompass.models import DreamStdecModel

models = [
    dict(
        type=DreamStdecModel,
        abbr='dream-instruct-7b-stdec',
        path=__import__('stdec_paths').DREAM_MODEL_PATH,
        max_out_len=1024,
        batch_size=1,
        run_cfg=dict(num_gpus=1),
    )
]

