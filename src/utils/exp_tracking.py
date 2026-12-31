import os

import wandb
from omegaconf import OmegaConf

def init_wandb(config, mode = os.environ['WANDB_MODE']):
    config_dict = OmegaConf.to_container(config, throw_on_missing=True)

    wandb.init(
        project = 'CS336-Language-Modelling-from-Scratch',
        name = config.experiment.name,
        group = config.experiment.name,
        config = config_dict,
        tags = config.experiment.wandb_tags,
        mode = mode,
        notes = config.experiment.notes
    )
