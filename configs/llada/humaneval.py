from mmengine.config import read_base
with read_base():
    from ...evaluation.opencompass.opencompass.configs.datasets.humaneval.humaneval_gen_8e312c import \
        humaneval_datasets
    from ...evaluation.opencompass.opencompass.configs.models.dllm.llada_instruct_8b_stdec import \
        models as llada_instruct_8b_models
datasets = humaneval_datasets
models = llada_instruct_8b_models
eval_cfg = {'gen_blocksize': 32, 'gen_length': 512, 'gen_steps': 512, 'batch_size_': 1, 'batch_size': 1, 'sigma': 1.0, 'kernel_size': 5, 'low_conf_threshold': 0.3, 'high_conf_threshold': 0.9, 'relax_factor': 0.85}
for model in models:
    model.update(eval_cfg)
from opencompass.partitioners import NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLInferTask
infer = dict(
    partitioner=dict(
        type=NumWorkerPartitioner,
        num_worker=7,   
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