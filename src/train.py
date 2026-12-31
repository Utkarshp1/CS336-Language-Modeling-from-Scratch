import os
from pathlib import Path

import hydra
import torch
import wandb
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig

import utils
import dataloader

module_dir = Path(__file__).resolve().parent.parent

def get_point_in_time_val_loss(running_loss_sum, context_length,
                               num_seq_processed):

    return running_loss_sum / (context_length * num_seq_processed)

class Trainer:
    def __init__(self, cfg, random_seed_seq):
        self.cfg = cfg

        self.train_data, self.val_data = dataloader.load_encoded_data(cfg.data)
        self.dataloader_rng = utils.get_rng(random_seed_seq)
        self.device = torch.device(
            f'cuda:{self.cfg.cuda.gpu_id}' if cfg.cuda.use_cuda and torch.cuda.is_available() else 'cpu')

        self.lm = instantiate(cfg.architecture, device = self.device)
        self.optimiser = instantiate(cfg.optimiser, params = self.lm.parameters())
        self.lr_scheduler = instantiate(cfg.lr_scheduler)
        self.loss = instantiate(cfg.loss)
        self.clip_gradients = instantiate(cfg.gradient_clipping)

        if cfg.experiment.resume is not None:
            self.curr_iter = utils.load_checkpoint(
                cfg.experiment.resume, self.lm, self.optimiser)
        else:
            self.curr_iter = 0

    def train(self):
        self.lm.train()

        tbar = tqdm(range(self.curr_iter, self.curr_iter + self.cfg.experiment.eval_every))
        for i in tbar:
            X, y = dataloader.load_batch(
                self.train_data, numpy_rng=self.dataloader_rng,
                device=self.device, **self.cfg.dataloader)

            lr = self.lr_scheduler(it = i)
            for group in self.optimiser.param_groups:
                group['lr'] = lr

            self.optimiser.zero_grad()

            pred = self.lm(X)
            loss = self.loss(pred, y)

            loss.backward()
            self.clip_gradients(self.lm.parameters())
            self.optimiser.step()

            tbar.set_description('train_loss: %.4f ' % loss.item() + 'train_perplexity: %.4f' % np.exp(loss.item()))
            wandb.log({'train/loss' : loss.item(), 'train/perplexity': np.exp(loss.item())})
            self.curr_iter = i + 1

    def val(self):
        '''
            TODO: Think about overflow in loss calculation for large datasets.
            We can do use random samples of batches for evaluattion.
        '''

        self.lm.eval()

        val_dataloader = dataloader.load_val_batch(
            self.val_data, device=self.device, **self.cfg.val_dataloader)

        running_loss = 0
        num_seq = 0

        tbar = tqdm(val_dataloader)
        for X, y in tbar:
            with torch.no_grad():
                pred = self.lm(X)
                loss = self.loss(pred, y, reduction='sum')
                num_seq += X.shape[0]

            running_loss += loss.item()
            point_in_time_loss = get_point_in_time_val_loss(
                running_loss, self.cfg.architecture.context_length, num_seq)

            tbar.set_description('val_loss: %.4f ' % point_in_time_loss + 'val_perplexity: %.4f' % np.exp(point_in_time_loss))
            wandb.log({'val/loss': point_in_time_loss, 'val/perplexity': np.exp(point_in_time_loss)}, step=self.curr_iter)

@hydra.main(config_path= str(module_dir / "configs"), config_name="train")
def run(config):
    OmegaConf.resolve(config)
    assert config.experiment.eval_every == config.experiment.save_every, "eval_every and save_every should be same"

    utils.check_required_env_vars()

    if config.debug:
        utils.exp_tracking.init_wandb(config, mode='disabled')
    else:
        path = os.path.join(HydraConfig.get().runtime.output_dir, 'resolved_config.yaml')
        OmegaConf.save(config, path)
        wandb.login(key=os.environ["WANDB_API_KEY"])
        utils.exp_tracking.init_wandb(config)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.cuda.gpu_id)

    seed_seq = utils.seed_everything(config.experiment.seed)
    trainer = Trainer(config, seed_seq)
    while trainer.curr_iter < trainer.cfg.experiment.max_iters:
        trainer.train()
        trainer.val()
        if not config.debug:
            utils.save_checkpoint(trainer.lm, trainer.optimiser,
                                trainer.curr_iter,
                                f'checkpoint_{trainer.curr_iter}.pth')


if __name__ == '__main__':
    run()