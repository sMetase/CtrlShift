from typing import Literal, Optional, Tuple, Dict, List, Any, Annotated, Union
from pydantic import BaseModel, Field, TypeAdapter
import yaml


class BaseModelConfig(BaseModel):
    type: str
    model: Literal['gte-1.5b', 'bge-m3', 'gte-7b', 'qwen3-0.6b', 'qwen3-4b', 'qwen3-8b', 'sfr', 'qwen3-0.6b-gen', 'gemma3-1b-it', 'gemma3-1b-pt', 'mistral', 'phi'] = 'gte-1.5b'
    device: Literal['cuda', 'cpu'] = 'cuda'

    loss_retrieval_temp: float = 0.035


class CtrlShiftConfig(BaseModelConfig):
    type: Literal["ctrlshift"] = "ctrlshift"
    pool_method: Literal['default', 'mean', 'max', 'sp', 'la'] = 'mean'
    insert_method: Literal['append', 'prepend', 'add', 'attach', 'adapter', 'ptuning', 'soft_prompt'] = 'attach'
    num_virtual_tokens: int = 3

    fuse: bool = True
    use_prior: bool = False
    normalize_vec: bool = False

    lang_model_config: Optional[Dict[str, Any]] = None

    bridge_dim: int = 128
    bridge_hidden_dim: int = 512
    bridge_full_mode: bool = True
    free_nats: float = 0.5
    maxsim_num_proxies: int = 8
    use_shift: bool = True
    
    adapter: Literal['base', 'gate', 'bn', 'film', 'layer', 'control_net'] = 'base'
    # adapter_injection_layers: List[int] = [0, 9, 23]


class LoraFTConfig(BaseModelConfig):
    type: Literal["lora"] = "lora"
    r: int = 8
    alpha: float = 1.0
    dropout: float = 0.2


class PTFTConfig(BaseModelConfig):
    type: Literal["pt"] = "pt"
    num_virtual_tokens: int = 64


ModelConfigUnion = Annotated[
    Union[CtrlShiftConfig, LoraFTConfig, PTFTConfig],
    Field(discriminator="type")
]

class TrainConfig(BaseModel):
    exp_name: Optional[str] = None
    dataset: Literal['ancient_chinese', 'english', 'modern_chinese', 'msmacro'] = 'ancient_chinese'
    batch_size: int = 256
    eval_bs: int = 512
    epoch: int = 50
    k_recall: int = 10
    lr_scheduler_type: Literal['cosine', 'plateau', 'warm_restart', 'onecycle'] = 'cosine'
    lr: float = 1e-3
    warmup_steps: int = 500
    lr_min: float = 1e-5
    lr_decay_factor: float = 0.5
    plateau_patience: int = 1
    accumulate_grad_batches: int = 1

    use_token_cache: bool = False

    cosine_restart_T0: int = 364 * 10
    cosine_restart_Tmult: int = 2

    proxy_lr: float = 1e-5

    enabled_losses: Dict[str, bool] = Field(default_factory=lambda: {
        "loss_retrieval": True,
        "loss_kl": True,
        "loss_recon": False,
        "loss_distill": False,
        "loss_pred": False,
    })

    loss_weights: Dict[str, float] = Field(default_factory=lambda: {
        "loss_retrieval": 1.0,
        "loss_kl": 0.1,
        "loss_recon": 0.2,
        "loss_distill": 0.2,
        "loss_pred": 0.2,
    })

    loss_weight_formulas: Dict[str, Optional[str]] = Field(default_factory=lambda: {
        "loss_kl": "0.00002 + 0.006 * progress",
        "loss_retrieval": None,
        "loss_recon": None,
        "loss_distill": None,
        "loss_pred": 0.2,
    })


class MainConfig(BaseModel):
    train: TrainConfig = Field(default_factory=TrainConfig)
    model: ModelConfigUnion = Field(default_factory=CtrlShiftConfig)


def load_yaml_to_config(path: str) -> MainConfig:
    with open(path, 'r') as f:
        raw_dict = yaml.safe_load(f)

    train = TrainConfig(**raw_dict.get("train", {}))

    model_raw = raw_dict.get("model", {})
    if "type" not in model_raw:
        model = CtrlShiftConfig(**model_raw)
    else:
        model_adapter = TypeAdapter(ModelConfigUnion)
        model = model_adapter.validate_python(model_raw)

    return MainConfig(train=train, model=model)


def save_config_to_yaml(cfg: MainConfig, path: str):
    with open(path, 'w') as f:
        yaml.safe_dump(cfg.model_dump(), f, sort_keys=False)