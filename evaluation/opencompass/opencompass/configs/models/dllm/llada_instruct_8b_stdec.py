from opencompass.models import LLaDAStdecModel

models = [
    dict(
        type=LLaDAStdecModel,
        abbr='llada-8b-instruct-stdec',
        path=__import__('stdec_paths').LLADA_MODEL_PATH,
        max_out_len=1024,
        batch_size=1,
        run_cfg=dict(num_gpus=1),
    )
]

