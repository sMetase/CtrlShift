import torch
torch.set_float32_matmul_precision('high')
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from torch.utils.data import DataLoader
from torch.optim import AdamW
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.tuner import Tuner
from pytorch_lightning import seed_everything


from src.models_main import CtrlShiftModel, retrieval_pseudo_rank_loss
from src.utils import *
from src.data import prepare_cached_dataset, PoetryRetrievalDataset, get_dataset_fullname
from src.models_embs import LangModel, load_lang_model
from src.eval import evaluate, evaluate_with_baseline_compare
from src.config import *

from typing import Literal, Optional, Dict, Any, Callable
from pprint import pprint
import logging
logger = logging.getLogger(f"PoemRec.{__name__}")


def collate_fn(batch):
    batch_qids = [item["query_id"] for item in batch]
    batch_cids = [item["corpus_id"] for item in batch]
    batch_qtexts = [item["query_text"] for item in batch]
    batch_ctexts = [item["corpus_text"] for item in batch]

    if batch[0]["vec"] is not None:
        batch_vecs = torch.stack([item["vec"] for item in batch])
    else:
        batch_vecs = None

    # if batch[0]["query_tokens"] is not None:
    #     query_tokens = {
    #         k: torch.stack([item["query_tokens"][k] for item in batch])
    #         for k in batch[0]["query_tokens"]
    #     }
    # else:
    #     query_tokens = None

    # if batch[0]["corpus_tokens"] is not None:
    #     corpus_tokens = {
    #         k: torch.stack([item["corpus_tokens"][k] for item in batch])
    #         for k in batch[0]["corpus_tokens"]
    #     }
    # else:
    #     corpus_tokens = None

    return {
        "query_ids": batch_qids,
        "corpus_ids": batch_cids,
        "query_texts": batch_qtexts,
        "corpus_texts": batch_ctexts,
        # "query_tokens": query_tokens,
        # "corpus_tokens": corpus_tokens,
        "vecs": batch_vecs,
    }


def get_precision_by_gpu():
    device_name = torch.cuda.get_device_name(0).lower()
    if "a100" in device_name or "a800" in device_name:
        return "bf16-mixed"
    # elif "4090" in device_name:
    #     return "16-mixed"
    else:
        return "32-true" # fallback for unsupported/unknown cards


def compile_loss_function(config: TrainConfig) -> Callable[[Dict[str, Any], int, int], Any]:
    weight_fns = {}
    for name in config.enabled_losses:
        if not config.enabled_losses[name]:
            continue

        formula = config.loss_weight_formulas.get(name)
        if formula:
            try:
                weight_fns[name] = eval(f"lambda progress: {formula}")
            except Exception as e:
                logger.warning(f"[Warning] Invalid formula for {name}, fallback to static weight. Error: {e}")
                static_weight = config.loss_weights.get(name, 0.0)
                weight_fns[name] = lambda progress, w=static_weight: w
        else:
            static_weight = config.loss_weights.get(name, 0.0)
            weight_fns[name] = lambda progress, w=static_weight: w

    def compute_loss(loss_dict: Dict[str, Any], step: int, total_steps: int):
        progress = step / total_steps if total_steps > 0 else 0.0
        return sum(
            weight_fns[name](progress) * loss_value
            for name, loss_value in loss_dict.items()
            if loss_value is not None and name in weight_fns
        )

    return compute_loss


class CtrlShiftDataModule(pl.LightningDataModule):
    def __init__(self, 
                 batch_size: int, 
                 embedder: str | LangModel = 'qwen3-0.6b',
                 dataset: str = 'quoter/ancient_chinese',
                 force_reload: bool = False
        ):
        super(CtrlShiftDataModule, self).__init__()
        self.batch_size = batch_size
        self.dataset_name = dataset
        self.embedder = embedder
        self.force_reload = force_reload

    def setup(self, stage=None):
        splits = ['train']
        force = (stage == "fit") and self.force_reload
        self.datasets = prepare_cached_dataset(model=self.embedder, dataset_name=self.dataset_name, splits=splits, force_reload=force)

    def train_dataloader(self):
        return DataLoader(
            self.datasets['train'],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=12,
            pin_memory=True,
            collate_fn=collate_fn,
            drop_last=True
        )

    def val_dataloader(self):
        # Return empty iterable to prevent Lightning error
        dummy_data = [torch.tensor([0])]
        return DataLoader(dummy_data, batch_size=1)

    def test_dataloader(self):
        # Return empty iterable to prevent Lightning error
        dummy_data = [torch.tensor([0])]
        return DataLoader(dummy_data, batch_size=1)


def build_scheduler(optimizer, config: TrainConfig, steps_per_epoch: int):
    if config.lr_scheduler_type == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config.cosine_restart_T0,
            eta_min=config.lr_min
        )
        return {
            'scheduler': scheduler,
            'interval': 'step',
            'frequency': 1
        }

    elif config.lr_scheduler_type == 'plateau':
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=config.lr_decay_factor,
            patience=config.plateau_patience,
            threshold=1e-3,
        )
        return {
            'scheduler': scheduler,
            'interval': 'epoch',
            'monitor': f'val/Recall@{config.k_recall}',
            'frequency': 1
        }

    elif config.lr_scheduler_type == 'warm_restart':
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.cosine_restart_T0,
            T_mult=config.cosine_restart_Tmult,
            eta_min=config.lr_min
        )
        return {
            'scheduler': scheduler,
            'interval': 'step',
            'frequency': 1
        }
    
    elif config.lr_scheduler_type == 'onecycle':
        from torch.optim.lr_scheduler import OneCycleLR

        if not hasattr(config, 'onecycle_max_lr'):
            if not hasattr(config, 'lr'):
                raise ValueError("For OneCycleLR, 'config.onecycle_max_lr' or a general 'config.lr' must be defined.")
            max_lr = config.lr
            logger.info(f"INFO: Using 'config.lr' ({max_lr}) as max_lr for OneCycleLR.")
        else:
            max_lr = config.onecycle_max_lr

        total_steps = int(steps_per_epoch * getattr(config, 'epoch', 20) / config.accumulate_grad_batches)
        if not total_steps > 0:
            raise ValueError("Total steps must be greater than 0 for OneCycleLR. Check your epoch and batch size settings.")

        # Optional parameters with defaults if not provided in config
        pct_start = getattr(config, 'onecycle_pct_start', 0.02)
        anneal_strategy = getattr(config, 'onecycle_anneal_strategy', 'cos')
        div_factor = getattr(config, 'onecycle_div_factor', 30.0)
        final_div_factor = getattr(config, 'onecycle_final_div_factor', 1e4)
        # three_phase = getattr(config, 'onecycle_three_phase', False) # If you want to use three_phase

        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start,
            anneal_strategy=anneal_strategy,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            # three_phase=three_phase # Uncomment if you add three_phase to config
        )
        return {
            'scheduler': scheduler,
            'interval': 'step', # OneCycleLR updates learning rate each step
            'frequency': 1
            # 'monitor' is not typically used with OneCycleLR as its schedule is pre-defined
        }

    else:
        raise ValueError(f"Unsupported lr_scheduler_type: {config.lr_scheduler_type}")
    

class CtrlShift(pl.LightningModule):
    def __init__(self, config: Optional[MainConfig]=None, git_hash: Optional[str] = None, **kwargs):
        super().__init__()
        if config is None:
            config = MainConfig(**kwargs)
        self.save_hyperparameters(config.model_dump() | {"git_hash": git_hash} )
        self.use_shift = config.model.use_shift
        self.config = config.train
        self.model_config = config.model
        self.dataset_name = get_dataset_fullname(config.train.dataset)

        self.csm = CtrlShiftModel(config=config.model)
        self.loss_fn = compile_loss_function(self.config)
        self.lr = self.config.lr
        self.proxy_lr = self.config.proxy_lr
        self.batch_size = self.config.batch_size


        # for param in self.csm.lang_model.parameters():
        #     param.requires_grad = False
        # self.csm.lang_model.eval()


    def forward(self, **kargs):
        return self.csm(**kargs)

    def training_step(self, batch, batch_idx):
        if self.use_shift:
            e_poem_in_context = batch['vecs']
            e_poem_in_context = e_poem_in_context.to(self.device)

        if self.config.use_token_cache:
            x_token_cache = batch['query_tokens']
            y_token_cache = batch['corpus_tokens']

            output = self.csm.forward(
                query_token_cache=x_token_cache,
                corpus_token_cache=y_token_cache,
                e_poem_in_context=e_poem_in_context if self.use_shift else None,
                enabled_losses=self.config.enabled_losses,
            )

        else:
            x_text = batch['query_texts']
            y_text = batch['corpus_texts']
    
            output = self.csm(
                query_texts=x_text,
                corpus_texts=y_text,
                e_poem_in_context=e_poem_in_context if self.use_shift else None,
                enabled_losses=self.config.enabled_losses,
            )

        losses = output['losses']

        step = self.global_step
        total_steps = self.trainer.estimated_stepping_batches
        loss = self.loss_fn(losses, step, total_steps)
        if loss is None:
            logger.warning(f"Warning: Computed total_loss is None at step {step}/{total_steps}. Check if all enabled losses are correctly configured and weighted.")
            return None
        
        indicator = output['indicator']
        metrics_to_log = {f"KL_Indicator/{key}": value for key, value in indicator.items()}
        self.log_dict(
            metrics_to_log,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True
        )

        log_frequency = 100
        if (self.global_step % log_frequency) == 0:
            raw_kl_per_dim_vector = output['kl_per_dim_avg_over_batch']
            if raw_kl_per_dim_vector is not None and raw_kl_per_dim_vector.numel() > 0:
                self.logger.experiment.add_histogram(
                    "KL_Per_Dimension_Distribution/Raw_KL_Avg_Over_Batch",
                    raw_kl_per_dim_vector.detach().cpu().numpy(),
                    global_step=self.global_step
                )
        

        self.log("train/loss_total", loss, sync_dist=True, on_step=True, on_epoch=False)
        for name, val in losses.items():
            if val is not None and self.config.enabled_losses.get(name, False):
                self.log(f"train/{name}", val, sync_dist=True, on_step=True, on_epoch=False)

        current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log("train/lr", current_lr, prog_bar=True, sync_dist=True)

        if output.get('query_mu') is not None:
            self.log("train/query_mu_mean", output['query_mu'].mean().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/query_mu_std", output['query_mu'].std().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/query_logvar_mean", output['query_logvar'].mean().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/query_logvar_std", output['query_logvar'].std().item(), sync_dist=True, on_step=True, on_epoch=False)

        if output.get('corpus_mu') is not None:
            self.log("train/corpus_mu_mean", output['corpus_mu'].mean().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/corpus_mu_std", output['corpus_mu'].std().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/corpus_logvar_mean", output['corpus_logvar'].mean().item(), sync_dist=True, on_step=True, on_epoch=False)
            self.log("train/corpus_logvar_std", output['corpus_logvar'].std().item(), sync_dist=True, on_step=True, on_epoch=False)

        return loss
    
    def on_before_optimizer_step(self, optimizer):
        grad_info = {}
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad_info[name] = {
                    'mean': param.grad.mean().item(),
                    'std': param.grad.std().item(),
                    'norm': param.grad.norm().item()
                }
        self.epoch_gradients.append(grad_info)
    

    def on_before_optimizer_step(self, optimizer):
        if self.trainer.global_step % 200 == 0:
            for k, v in self.named_parameters():
                grad = v.grad
                if grad is not None and grad.requires_grad and grad.numel() > 0 and torch.any(grad != 0):
                    self.logger.experiment.add_histogram(
                        tag=f"Grad/{k}", values=grad.detach().cpu().float(), global_step=self.trainer.global_step
                    )


    def validation_step(self, batch, batch_idx):
        return {"dummy": torch.tensor(0.0, device=self.device)}


    def on_validation_epoch_end(self):
        metrics = evaluate(
            csm=self.csm,
            dataset=self.dataset_name,
            split='val',
            k=self.config.k_recall,
            device="cuda",
            batch_size=self.config.eval_bs,
            use_cpu=False,
        )
        recall = metrics.get(f"Recall@{self.config.k_recall}", 0.0)
        self.log(f"val/Recall@{self.config.k_recall}", recall, prog_bar=True, sync_dist=True)
        self.log("hp_metric", recall) 
        for key, val in metrics.items():
            self.log(f"val/{key}", val, prog_bar=(key == f"Recall@{self.config.k_recall}"), sync_dist=True)


        if hasattr(self, "logger") and hasattr(self.logger, "experiment"):
            for name, param in self.csm.named_parameters():
                if param.requires_grad and param.numel() > 0:
                    self.logger.experiment.add_histogram(
                        f"val/param_{name}", param.detach().cpu().float(), global_step=self.global_step
            )
        
        return {f"val/recall@{self.config.k_recall}": torch.tensor(recall, device=self.device)}


    def test_step(self, batch, batch_idx):
        return {"dummy": 0.0}


    def on_test_epoch_end(self):
        metrics = evaluate_with_baseline_compare(
            csm=self.csm,
            dataset=self.dataset_name,
            split='test',
            k=self.config.k_recall,
            device="cuda",
            batch_size=self.config.eval_bs,
            use_cpu=True,
        )
        recall = metrics.get(f"recall@{self.config.k_recall}", 0.0)
        for key, val in metrics.items():
            self.log(f"test/{key}", val, sync_dist=True)
        return {f"test/recall@{self.config.k_recall}": torch.tensor(recall, device=self.device)}


    def configure_optimizers(self):

        param_groups = [
            {
                "params": self.csm.bridge.decoder.parameters(),
                "lr": 0.01,
            },
            {
                "params": [p for n, p in self.csm.bridge.named_parameters() if not n.startswith("decoder.")],
                "lr": self.lr,
            },
        ]

        # if getattr(self.csm.config, "pool_method", None) == 'maxsim' and hasattr(self.csm, 'sniffer') and self.csm.sniffer is not None:
        #     param_groups.append({
        #         "params": self.csm.sniffer.parameters(),
        #         "lr": self.proxy_lr
        #     })
        
        optimizer = AdamW(
            param_groups,
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-6,
            weight_decay=0.01
        )

        logger.info("[Optimizer Configured]")
        for i, group in enumerate(optimizer.param_groups):
            logger.info(f"group {i}: lr = {group['lr']}, num params = {len(group['params'])}")

        scheduler_config = build_scheduler(optimizer, self.config, len(self.trainer.datamodule.train_dataloader()))
        return {
            'optimizer': optimizer,
            'lr_scheduler': scheduler_config
        }


def fast_eval():
    """
    A standalone evaluation function that uses a robust, manual loading logic
    to correctly handle potential parameter name mismatches in checkpoints.
    """
    checkpoint_path = input("Input the checkpoint path:\t")
    # checkpoint_path = "runs/qwen3-0.6b/lora/version_1/checkpoints/best.ckpt"

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        logger.error(f"Invalid checkpoint path: {checkpoint_path}")
        return

    logger.info(f"Loading checkpoint for evaluation: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    
    if 'hyper_parameters' not in checkpoint:
        raise KeyError("Could not find 'hyper_parameters' in the checkpoint. Please ensure you are loading a valid PyTorch Lightning checkpoint.")
    hparams = checkpoint['hyper_parameters']
    
    config = MainConfig(**hparams)
    
    model_impl_map = {'ctrlshift': CtrlShift}
    if config.model.type not in model_impl_map:
        raise ValueError(f"Unknown model type '{config.model.type}' found in checkpoint's config.")
    
    model_impl = model_impl_map[config.model.type]
    model_to_load = model_impl(config=config)

    checkpoint_state_dict = checkpoint['state_dict']
    new_state_dict = {}
    
    prefix_in_checkpoint = "lora_model."
    prefix_in_current_model = "ft_model."

    keys_renamed_count = 0
    for k, v in checkpoint_state_dict.items():
        if k.startswith(prefix_in_checkpoint):
            # Create the new key by replacing the old prefix with the new one
            new_key = prefix_in_current_model + k[len(prefix_in_checkpoint):]
            new_state_dict[new_key] = v
            keys_renamed_count += 1
        else:
            new_state_dict[k] = v
            
    if keys_renamed_count > 0:
        logger.info(f"Successfully renamed {keys_renamed_count} keys from '{prefix_in_checkpoint}' to '{prefix_in_current_model}' to match current model structure.")
    else:
        logger.warning(f"No keys with prefix '{prefix_in_checkpoint}' were found to rename. Loading state dict as-is.")

    missing_keys, unexpected_keys = model_to_load.load_state_dict(new_state_dict, strict=False)

    lora_keys_in_model = {k for k in model_to_load.state_dict().keys() if 'lora' in k}
    still_missing_lora_keys = [k for k in lora_keys_in_model if k in missing_keys]

    if still_missing_lora_keys:
         logger.error(f"FATAL: LoRA weights still failed to load. The following LoRA keys were not found in the checkpoint after renaming: {still_missing_lora_keys[:5]}...")
         return
    else:
         logger.info("LoRA adapter weights appear to be loaded successfully.")

    metrics = evaluate_with_baseline_compare(
            csm=model_to_load,
            dataset='msmacro',
            split='eval',
            k=10,
            device="cuda",
            batch_size=64,
            use_cpu=True
        )
    pprint(metrics)

    # trainer = Trainer(accelerator="gpu", devices=1, logger=False) # No need for logger in fast_eval

    # model_to_load.dataset_name = get_dataset_fullname(dataset_name='english')
    # data_module = CtrlShiftDataModule(
    #     batch_size=model_to_load.config.batch_size, 
    #     embedder=model_to_load.ft_model, # Correctly reference the ft_model for dataloader
    #     dataset=model_to_load.dataset_name,
    # )

    # # 7. Run the test.
    # logger.info("Starting evaluation...")
    # trainer.test(model=model_to_load, datamodule=data_module)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train CtrlShift in different modes.")
    parser.add_argument("--mode", type=str, default="common", choices=["common", "debug", "eval"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--savelog", action='store_true')
    parser.add_argument("--remake_dataset", action='store_true')
    parser.add_argument("--no_test", action='store_true')
    args = parser.parse_args()

    if args.mode == 'eval':
        fast_eval()
        return
    
    if args.config is not None:
        config = load_yaml_to_config(args.config)
        model_config = config.model
        train_config = config.train

    if args.exp_name is None and train_config.exp_name is None:
        train_config.exp_name = input("Input this exp name:\t")

    commit_hash, _ = get_git_info(require_clean=True if args.mode != 'debug' else False)
    exp_name = train_config.exp_name

    model_impl_map = {
        'ctrlshift': CtrlShift,
    }

    setup_logger(name="PoemRec", 
                log_file=f"./save/logs/{exp_name}.log" if args.savelog else None,
                level=logging.INFO if args.mode != 'debug' else logging.DEBUG,
                )

    tb_logger = TensorBoardLogger(
                        save_dir=f"./runs/{exp_name}" if args.mode != 'debug' else "./runs/debug", 
                        name="", 
                        version=None
                        )

    seed_everything(42, workers=True)
    model_impl = model_impl_map[model_config.type]
    model: CtrlShift = model_impl(
        config=config,
        git_hash=commit_hash
    )

    logger.info("=========== Model Config ===========")
    pprint(vars(model_config))
    logger.info("=========== Train Config ===========")
    pprint(vars(train_config))
    
    data_module = CtrlShiftDataModule(batch_size=model.config.batch_size, 
                                    embedder=model.csm.lang_model if model.model_config.type == 'ctrlshift'
                                        else model.ft_model,
                                    dataset=model.dataset_name,
                                    force_reload=args.remake_dataset                           
                                    )

    early_stop_callback = EarlyStopping(
        monitor=f"val/Recall@{model.config.k_recall}",
        mode="max",
        patience=5
    )

    best_ckpt_callback = ModelCheckpoint(
        monitor=f"val/Recall@{model.config.k_recall}",
        mode="max",
        save_top_k=1,
        save_last=True,
        # dirpath=f"./runs/{exp_name}/checkpoints",
        filename="best"
    )

    trainer = Trainer(
        fast_dev_run=True if args.mode == 'debug' else False,
        accelerator="gpu",
        devices=1,
        max_epochs=model.config.epoch,
        precision=get_precision_by_gpu(),
        logger=tb_logger,
        callbacks=[early_stop_callback, best_ckpt_callback, RichProgressBar()],
        num_sanity_val_steps=0,
        log_every_n_steps=5,
        gradient_clip_val=5.0,
        accumulate_grad_batches=train_config.accumulate_grad_batches,
        # profiler=profiler
    )


    trainer.fit(model, data_module)

    if not args.no_test:

        if trainer.fast_dev_run:
            logger.warning("Fast dev run is enabled, skipping checkpoint loading.")
            trainer.test(model, datamodule=data_module)
        else:
            best_path = trainer.checkpoint_callback.best_model_path
            logger.info(f"Loading best checkpoint from: {best_path}")
            model = model_impl.load_from_checkpoint(best_path)
            trainer.test(model, datamodule=data_module)


if __name__ == '__main__':
    main()