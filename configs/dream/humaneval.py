from mmengine.config import read_base
with read_base():
    from ...evaluation.opencompass.opencompass.configs.datasets.humaneval.humaneval_gen_8e312c import \
        humaneval_datasets
    from ...evaluation.opencompass.opencompass.configs.models.dllm.dream_instruct_7b_stdec import \
        models as dream_instruct_7b_models
datasets = humaneval_datasets
models = dream_instruct_7b_models
eval_cfg = {'gen_blocksize': 32, 'gen_length': 512, 'gen_steps': 512, 'batch_size_': 1, 'batch_size': 1, 'alg':'confidence_threshold', 'alg_temp':0., 'top_p':None, 'top_k':None, 'sigma': 1.0, 'kernel_size': 5, 'low_conf_threshold': 0.3, 'high_conf_threshold': 0.9, 'relax_factor': 0.85}
for model in models:
    model.update(eval_cfg)
from opencompass.partitioners import NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLInferTask
infer = dict(
    partitioner=dict(
        type=NumWorkerPartitioner,
        num_worker=8,   
        num_split=None,  
        min_task_size=16, 
    ),
    runner=dict(
        type=LocalRunner,
        max_num_workers=64,
        task=dict(type=OpenICLInferTask),
        retry=5
    ),
)