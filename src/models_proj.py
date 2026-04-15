import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from typing import Optional, Tuple, Dict


class VAEBridge(nn.Module):
    def __init__(self, input_dim: int, 
                 latent_dim: int, 
                 hidden_dim: int = 512, 
                 dropout_prob: float = 0.2,
                 prior_hidden_dim: int = 512,
                 use_prior: bool = False,
                 device: Optional[torch.device] = None,
                ):
        super().__init__()
        self.use_prior = use_prior
        self.device = device or torch.device("cpu")

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, latent_dim * 2)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, input_dim)
        )

        self.control_head = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout_prob),
                nn.Linear(hidden_dim, input_dim)
            )

        self.gamma_proj = nn.Linear(latent_dim, input_dim)

        self._init_weights()
        self.to(self.device)


    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        
        if deterministic:
            latent = mu
        else:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            latent = mu + eps * std
        
        # return  F.normalize(latent, p=2, dim=-1)
        return latent
        
    

    def forward(self, 
                lm_vec: Tensor, 
                inference: bool = False, 
                use_shift: bool = False,
                fuse: bool = False,
            ) -> Dict[str, Tensor]:
        
        h = self.encoder(lm_vec)
        mu, logvar = h.chunk(2, dim=-1)


        latent_z = self.reparameterize(mu=mu, logvar=logvar, deterministic=inference)
        e_shift_pred = self.decoder(latent_z)
        control_vec, control_vec_raw = self.get_control_vec(x_latent=latent_z, 
                                                            lm_aux=e_shift_pred if use_shift else lm_vec,
                                                            fuse=fuse
                                                            )
        

        return {
            'control_vec': control_vec,
            'control_vec_raw': control_vec_raw,
            'mu': mu,
            'logvar': logvar,
            'latent_z': latent_z,
            'raw_embs_pred': e_shift_pred
        }
    

    def get_prior(self, sp_gt: Tensor = None) -> Tuple[Tensor, Tensor]:
        return self.conditional_prior_net(sp_gt)


    def get_control_vec(self, x_latent: Tensor, lm_aux: Tensor=None, fuse: bool=False) -> Tuple[Tensor, Tensor]:

        control_vec = self.control_head(x_latent)

        if lm_aux is not None and fuse:
            gamma = self.gamma_proj(x_latent)
            lm_fused = gamma * lm_aux + control_vec
            return  lm_fused, control_vec
        else:
            return control_vec, control_vec


    def decode(self, x_latent: Tensor) -> Tensor:
        return self.decoder(x_latent)