import os
from pathlib import Path

import hydra
import torch
from tqdm import tqdm
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

import utils
import loss
import dataloader

module_dir = Path(__file__).resolve().parent.parent

class Trainer:
    def __init__(self, cfg, random_seed_seq):
        self.cfg = cfg

        # if not self.args.debug:
        #     start_wandb()
        #     init_wandb(self.args)

        self.train_data, self.val_data = dataloader.load_encoded_data(cfg.data)
        self.dataloader_rng = utils.get_rng(random_seed_seq)
        self.device = torch.device(
            f'cuda:{self.args.gpu_id}' if cfg.cuda.use_cuda and torch.cuda.is_available() else 'cpu')

        self.lm = instantiate(cfg.architecture, device = self.device)
        self.optimiser = instantiate(cfg.optimiser, params = self.lm.parameters())
        self.lr_scheduler = instantiate(cfg.lr_scheduler)
        self.loss = instantiate(cfg.loss)

        if cfg.experiment.resume is not None:
            cfg.experiment.start_iter = utils.load_checkpoint(
                cfg.experiment.resume, self.lm, self.optimiser)

    def train(self, curr_iter):
        self.lm.train()

        tbar = tqdm(range(curr_iter, curr_iter + self.cfg.experiment.eval_every))
        for _ in tbar:
            X, y = dataloader.load_batch(
                self.train_data, numpy_rng=self.dataloader_rng,
                device=self.device, **self.cfg.dataloader)

            self.optimiser.zero_grad()

            pred = self.lm(X)
            loss = self.loss(pred, y)

            loss.backward()
            self.optimiser.step()

            tbar.set_description('train_loss: %.4f ' % loss + 'train_perplexity: %.4f' % torch.exp(loss))

    def val(self):
        '''
            TODO: Fix loss calculation. Think about overflow for large datasets.
        '''

        self.lm.eval()

        val_dataloader = dataloader.load_val_batch(
            self.val_data, device=self.device, **self.cfg.val_dataloader)

        running_loss = 0

        tbar = tqdm(val_dataloader)
        for i, (X, y) in enumerate(tbar):
            with torch.no_grad():
                pred = self.lm(X)
                loss = self.loss(pred, y, reduction='sum')

            running_loss += loss

            tbar.set_description('train_loss: %.4f ' % (running_loss / (i + 1)) + 'train_perplexity: %.4f' % torch.exp((running_loss / (i + 1))))

@hydra.main(config_path= str(module_dir / "configs"), config_name="train")
def run(config):
    print(OmegaConf.to_yaml(config)) # Print the config in pretty format

    assert config.experiment.eval_every == config.experiment.save_every, "eval_every and save_every should be same"

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(config.cuda.gpu_id)

    seed_seq = utils.seed_everything(config.experiment.seed)
    trainer = Trainer(config, seed_seq)
    trainer.train(0)
    trainer.val()


if __name__ == '__main__':
    run()