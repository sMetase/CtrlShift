import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

from tqdm import tqdm
from typing import Literal, Optional, Tuple, Dict, List, Any
import logging
logger = logging.getLogger(f"PoemRec.{__name__}")

from .models_embs import load_lang_model
from .models_proj import VAEBridge
from .config import CtrlShiftConfig


class CtrlShiftModel(nn.Module):
    def __init__(self, config: CtrlShiftConfig):
        super().__init__()
        self.config = config
        self.device = config.device
        self.lang_model, lang_model_config = load_lang_model(self.config.model, device=self.config.device)
        self.config.lang_model_config = lang_model_config
        self.lm_dim = self.lang_model.config.hidden_size
        self.bridge_dim = self.config.bridge_dim
        self.bridge = VAEBridge(input_dim=self.lm_dim, 
                                latent_dim=self.bridge_dim, 
                                use_prior=config.use_prior, 
                                device=self.device,
                                hidden_dim=self.config.bridge_hidden_dim,
                            )
        self.control_vec_dim: int = self.lm_dim if self.config.bridge_full_mode else self.config.bridge_hidden_dim

        self.adapter_injectors = None
        self.soft_prompt_generator = None
        self.prefix_generator = None
        self.adapter_hook_handles = []

        self.latent_pooler = LatentAttentionPooler(
            hidden_dim=self.lm_dim,
            num_latents=512,
            num_heads=8                       
        ).to(self.device) if self.config.pool_method == 'la' else None

        for p in self.lang_model.parameters():
            p.requires_grad = False
        self.lang_model.eval()

        print("CtrlShift trainable parameters:")
        for n, p in self.named_parameters():
            if p.requires_grad:
                print(f" - {n}")


    def forward(
        self,
        query_texts: Optional[List[str]] = None,
        corpus_texts: Optional[List[str]] = None,
        e_poem_in_context: Optional[torch.Tensor] = None,
        enabled_losses: Optional[Dict[str, Any]] = None,
        query_token_cache: Optional[List[Dict[str, Any]]] = None,
        corpus_token_cache: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        assert (query_texts is not None) ^ (query_token_cache is not None), \
            "Must provide either query_texts or query_token_cache, but not both."
        assert (corpus_texts is not None) ^ (corpus_token_cache is not None), \
            "Must provide either corpus_texts or corpus_token_cache, but not both."
        
        if query_token_cache is not None and corpus_token_cache is not None:
            query_res = self._encode_impl(texts_token_cache=query_token_cache, mode = 'query', normalized=self.config.normalize_vec)
            corpus_res = self._encode_impl(texts_token_cache=corpus_token_cache, mode = 'corpus', normalized=self.config.normalize_vec)
        else:
            query_res = self._encode_impl(texts=query_texts, mode = 'query', normalized=self.config.normalize_vec)
            corpus_res = self._encode_impl(texts=corpus_texts, mode = 'corpus', normalized=self.config.normalize_vec)

        query_mu = query_res['mu']
        query_logvar = query_res['logvar']
        query_raw_embs = query_res['raw_embs']
        query_embs_pred = query_res['raw_embs_pred']
        query_final_embs = query_res['final_embs']
        query_latent = query_res['latents']

        corpus_mu = corpus_res['mu']
        corpus_logvar = corpus_res['logvar']
        corpus_raw_embs = corpus_res['raw_embs']
        corpus_embs_pred = corpus_res['raw_embs_pred']
        corpus_final_embs = corpus_res['final_embs']
        corpus_latent = corpus_res['latents']

        if self.config.use_shift:
            e_shift = e_poem_in_context - corpus_raw_embs.detach()
            # e_shift = e_poem_in_context

        if self.config.use_prior:
            prior_mu, prior_logvar = self.bridge.get_prior(sp_gt=e_shift)

        
        losses = {}
        indicator = {}

        if enabled_losses.get('loss_recon', False):
            # sim_query = F.cosine_similarity(query_control_vec_raw, e_shift, dim=-1)
            # sim_corpus = F.cosine_similarity(corpus_control_vec_raw, e_shift, dim=-1)
            # losses['loss_recon'] = 5 * ((1.0 - sim_query.mean() + 1.0 - sim_corpus.mean()) / 2)

            losses['loss_recon'] = (
                F.mse_loss(query_raw_embs, query_embs_pred) + 
                F.mse_loss(corpus_raw_embs, corpus_embs_pred)
            ) / 2
            
        kl_per_dim_avg_over_batch = None
        if enabled_losses.get('loss_kl', False):
            
            if self.config.use_prior:
                query_std = torch.exp(0.5 * query_logvar)
                corpus_std = torch.exp(0.5 * corpus_logvar)
                prior_std = torch.exp(0.5 * prior_logvar)

                # Create Normal distribution objects
                query_dist = Normal(query_mu, query_std)
                corpus_dist = Normal(corpus_mu, corpus_std)
                prior_dist = Normal(prior_mu, prior_std)
                
                # Calculate KL divergence
                # kl_divergence returns a tensor of shape (batch_size, latent_dim)
                query_kl_div_per_dim = kl_divergence(query_dist, prior_dist)
                corpus_kl_div_per_dim = kl_divergence(corpus_dist, prior_dist)
                kl_per_dim = torch.cat([query_kl_div_per_dim, corpus_kl_div_per_dim], dim=0)
                
                
            else:
                mu = torch.cat([query_mu, corpus_mu], dim=0)
                logvar = torch.cat([query_logvar, corpus_logvar], dim=0)
                kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

            if kl_per_dim is not None and kl_per_dim.numel() > 0:
                indicator['avg_raw_kl_per_dim_overall'] = kl_per_dim.mean().item()
                indicator['avg_raw_kl_sum_per_item'] = kl_per_dim.sum(dim=1).mean().item()

                kl_per_dim_avg_over_batch = kl_per_dim.mean(dim=0) # Shape: [latent_dim]
                indicator['raw_kl_per_dim_min'] = kl_per_dim_avg_over_batch.min().item()
                indicator['raw_kl_per_dim_max'] = kl_per_dim_avg_over_batch.max().item()
                indicator['raw_kl_per_dim_median'] = kl_per_dim_avg_over_batch.median().item()
                indicator['raw_kl_per_dim_std'] = kl_per_dim_avg_over_batch.std().item()

                active_dim_threshold = 0.1 
                num_active_dims = (kl_per_dim_avg_over_batch > active_dim_threshold).sum().item()
                indicator['num_active_dims'] = num_active_dims
                if kl_per_dim.shape[1] > 0:
                    indicator['active_dim_ratio'] = num_active_dims / kl_per_dim.shape[1]
                else:
                    indicator['active_dim_ratio'] = 0.0

                free_nats = self.config.free_nats
                dims_exceeding_free_nats_count = (kl_per_dim_avg_over_batch > free_nats).sum().item()
                indicator['dims_exceeding_free_nats'] = dims_exceeding_free_nats_count
                
                kl_excess = torch.clamp(kl_per_dim - free_nats, min=0.0)
                losses['loss_kl'] = kl_excess.sum(dim=-1).mean()

            else:
                logger.error("KL Loss calculate error.")

        if enabled_losses.get('loss_distill', False):
            shift_z, shift_mu, shift_logvar = self.bridge.encode_from_lm(lm_vec=e_shift)

            losses['loss_distill'] = 1.0 - F.cosine_similarity(shift_z.detach(), corpus_latent).mean()
            
            # losses['loss_distill'] = batch_wasserstein_distance_gaussian(mu1=corpus_mu, logvar1=corpus_logvar, mu2=shift_mu.detach(), logvar2=shift_logvar.detach())

        if enabled_losses.get('loss_retrieval', False):
            losses['loss_retrieval'] = retrieval_pseudo_rank_loss(query_embs=query_final_embs, 
                                                                  corpus_embs=corpus_final_embs, 
                                                                  temp_q2d=self.config.loss_retrieval_temp, 
                                                                  query_only=True,
                                                                )
        
        if enabled_losses.get('loss_pred', False) and self.config.use_shift:
            corpus_e_shift_pred = corpus_embs_pred
            # query_e_shift_pred = self.bridge.pred_shift(x_latent=query_latent)

            # losses['loss_pred'] = F.mse_loss(e_shift_pred, e_shift.detach())
            # losses['loss_pred'] = (
            #     retrieval_pseudo_rank_loss(query_embs=corpus_e_shift_pred, corpus_embs=e_shift.detach(), query_only=True) +
            #     retrieval_pseudo_rank_loss(query_embs=query_e_shift_pred, corpus_embs=e_shift.detach(), query_only=True)
            # ) / 2

            losses['loss_pred'] = retrieval_pseudo_rank_loss(query_embs=corpus_e_shift_pred, corpus_embs=e_shift.detach(), query_only=True)
            

        return {
            'query_embs': query_final_embs,
            'corpus_embs': corpus_final_embs,
            'query_mu': query_mu,
            'query_logvar': query_logvar,
            'corpus_mu': corpus_mu,
            'corpus_logvar': corpus_logvar,
            'losses': losses,
            'indicator': indicator,
            'kl_per_dim_avg_over_batch': kl_per_dim_avg_over_batch,
        }
    
    @torch.no_grad()
    def encode_queries(self, queries: List[str], *args, **kargs):
        return self.encode(texts=queries, mode='query', inference=True, *args, **kargs)
    
    @torch.no_grad()
    def encode_corpus(self, corpus: List[str], *args, **kargs):
        return self.encode(texts=corpus, mode='corpus', inference=True, *args, **kargs)
    

    def _get_raw_embs(self, 
                     texts: List[str] = None, 
                     max_length:int=512, 
                     return_kv:bool=False, 
                     return_token:bool=False,
                     pool_method: Literal['default','mean', 'max', 'max', 'maxsim', 'sp'] = 'default',
                     token_cache: Optional[List[Dict]] = None,
                     ) -> Dict[str, Any]:
        if token_cache:
            inputs = {k: v.to(self.device) for k, v in token_cache.items()}
        else:
            inputs = self.lang_model.tokenizer(
                        texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    ).to(self.device)

        outputs = self.lang_model.model(
            **inputs,
            use_cache=True if return_kv else False,
            output_hidden_states=True,
            return_dict=True
        )
        
        if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
            last_hidden_state = outputs.last_hidden_state
        else:
            last_hidden_state = outputs.hidden_states[-1]

        if pool_method == 'default':
            texts_lm = self.lang_model.default_pool(last_hidden_state, inputs["attention_mask"])
        elif pool_method == 'mean':
            texts_lm = self.lang_model.mean_pool(last_hidden_state, inputs["attention_mask"])
        elif pool_method == 'max':
            texts_lm = self.lang_model.max_pool(last_hidden_state, inputs["attention_mask"])
        elif pool_method == 'la':
            texts_lm = self.latent_pooler.forward(hidden_states=last_hidden_state, attention_mask=inputs["attention_mask"])
        elif pool_method == 'sp':
            texts_lm = self.lang_model.special_token_pool(hidden_states=last_hidden_state, 
                                                            input_ids = inputs['input_ids'],
                                                            special_token_id=self.config.lang_model_config.get("sp_tokenid")
                                                            )

        res = {}
        res['raw_embs'] = texts_lm
        if return_kv:
            res['kv_cache'] = outputs.past_key_values
        if return_token:
            res['input_ids'] = inputs['input_ids']
            res['attention_mask'] = inputs['attention_mask']

        return res


    def _encode_impl(self, 
               texts: List[str] = None,
               inference: bool = False, 
               max_length: int = 512,
               mode: Literal['query', 'corpus'] = 'query',
               normalized: bool = False,
               texts_token_cache: List[Dict[str, Any]] = None
            ) -> Dict[str, Any]:
        with torch.no_grad():
            if texts_token_cache is not None:
                raw_outputs = self._get_raw_embs(token_cache=texts_token_cache, return_kv=True, return_token=True, max_length=max_length, pool_method=self.config.pool_method)
            else:
                raw_outputs = self._get_raw_embs(texts=texts, return_kv=True, return_token=True, max_length=max_length, pool_method=self.config.pool_method)
        
        raw_embs: torch.Tensor = raw_outputs['raw_embs']

        if self.training:
            raw_embs.requires_grad_(True)

        bridge_out = self.bridge.forward(lm_vec=raw_embs, 
                                         inference=inference, 
                                         use_shift=( mode == 'corpus' and self.config.use_shift ),
                                         fuse=self.config.fuse,
                                        )
        
        control_vec = bridge_out['control_vec']

        if self.training:
            control_vec.requires_grad_(True)
        
        if normalized:
            control_vec = F.normalize(control_vec, p=-1)

        if self.config.insert_method not in ['attach', 'soft_prompt']:
            texts_embs = self.inject_control_embedding(
                            control_vec=control_vec, 
                            input_ids=raw_outputs['input_ids'],
                            attention_mask=raw_outputs['attention_mask'], 
                            method=self.config.insert_method, 
                            inference=inference
            )
        else:
            texts_embs = self.inject_control_embedding(
                            control_vec=control_vec, 
                            past_key_values=raw_outputs['kv_cache'], 
                            attention_mask=raw_outputs['attention_mask'], 
                            method=self.config.insert_method, 
                            inference=inference
            )

        return {
            'final_embs': texts_embs,
            'raw_embs': raw_embs,
            'latents': bridge_out['latent_z'],
            'raw_embs_pred': bridge_out['raw_embs_pred'],
            'mu': bridge_out['mu'],
            'logvar': bridge_out['logvar'],
            'control_vec': control_vec,
            'control_vec_raw': bridge_out['control_vec_raw']
        }
    
    def encode(
            self,
            texts: str | List[str],
            batch_size: int = 512,
            max_length: int = 512,
            show_progress: bool = False,
            inference: bool = False,
            mode: Literal['query', 'corpus'] = 'query'
        ):
        input_is_str = False
        if isinstance(texts, str):
            texts = [texts]
            input_is_str = True
        
        embs_list = []
        loop = tqdm(range(0, len(texts), batch_size)) if show_progress else range(0, len(texts), batch_size)
        for i in loop:
            batch_texts = texts[i:i+batch_size]
            outputs = self._encode_impl(texts=batch_texts, inference=inference, max_length=max_length, mode=mode)
            embs = outputs['final_embs']
            embs_list.append(embs)
        
        res = torch.cat(embs_list, dim=0)

        if input_is_str:
            return res[0]
        else:
            return res


    def inject_control_embedding(
        self,
        control_vec: torch.Tensor,                 # (B, D)
        attention_mask: torch.Tensor,            # (B, L)
        method: str = 'attach',
        input_ids: Optional[torch.Tensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        inference=False,
    ) -> torch.Tensor:

        if method not in ['attach', "soft_prompt"]:
            assert input_embeds is not None or input_ids is not None, "Must provide input_ids or input_embeds."

            if input_embeds is None:
                input_embeds = self.lang_model.model.get_input_embeddings()(input_ids)  # (B, L, D)
                B, L, D = input_embeds.shape


        if method == 'prepend':
            new_input_embeds = torch.cat(
                [input_embeds[:, :1], control_vec, input_embeds[:, 1:]],
                dim=1
            )
            new_input_embeds = new_input_embeds.to(dtype=torch.bfloat16)
            control_mask = torch.ones((B, 1), dtype=attention_mask.dtype, device=attention_mask.device)
            new_attention_mask = torch.cat(
                [attention_mask[:, :1], control_mask, attention_mask[:, 1:]],
                dim=1
            )
            position_ids = torch.arange(
                0, new_input_embeds.size(1), device=new_input_embeds.device
            ).unsqueeze(0).expand(B, -1)

            out = self.lang_model(
                inputs_embeds=new_input_embeds,
                attention_mask=new_attention_mask,
                position_ids=position_ids,
            )
        

        elif method == 'adapter':
            if self.adapter_injectors is None:
                raise ValueError("Adapters are not initialized. Check your model config.")

            with BaseAdapterInjector.managed_state(self.adapter_injectors.values(), control_vec=control_vec):
                out = self.lang_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            
            new_attention_mask = attention_mask
        
        elif method == 'soft_prompt':
            if self.soft_prompt_generator is None:
                raise ValueError("SoftPromptGenerator is not initialized. Check your model config.")

            soft_prompt_embeds = self.soft_prompt_generator(control_vec)
            
            virtual_token_embeds = control_vec.unsqueeze(1)
            
            virtual_token_mask = torch.ones(
                (virtual_token_embeds.shape[0], self.config.num_virtual_tokens),
                dtype=attention_mask.dtype,
                device=virtual_token_embeds.device
            )
            new_attention_mask = torch.cat([attention_mask, virtual_token_mask], dim=1)

            out = self.lang_model(
                inputs_embeds=soft_prompt_embeds,
                attention_mask=new_attention_mask,
                past_key_values=past_key_values,
            )

        elif method == 'append':
            control_vec = control_vec.unsqueeze(1)
            new_input_embeds = torch.cat(
                [input_embeds, control_vec],
                dim=1
            )
            control_mask = torch.ones((B, control_vec.size(1)), dtype=attention_mask.dtype, device=attention_mask.device)
            new_attention_mask = torch.cat(
                [attention_mask, control_mask],
                dim=1
            )
            position_ids = torch.arange(
                0, new_input_embeds.size(1), device=new_input_embeds.device
            ).unsqueeze(0).expand(B, -1)

            # token_type_ids = torch.zeros_like(new_attention_mask)

            out = self.lang_model(
                inputs_embeds=new_input_embeds,
                attention_mask=new_attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
            )

        elif method == 'attach':
            # Shape: (B, num_virtual_tokens, D)
            virtual_token_embeds = control_vec.unsqueeze(1)
            
            virtual_token_mask = torch.ones(
                (virtual_token_embeds.shape[0], virtual_token_embeds.shape[1]), 
                dtype=attention_mask.dtype,
                device=virtual_token_embeds.device
            )
            # new_attention_mask
            
            new_attention_mask = torch.cat([attention_mask, virtual_token_mask], dim=1)

            out = self.lang_model.model(
                inputs_embeds=virtual_token_embeds,
                attention_mask=new_attention_mask,
                past_key_values=past_key_values,
            )


        elif method == 'add':
            new_input_embeds = input_embeds + control_vec # (B, L, D)，broadcast 加法
            new_attention_mask = attention_mask
            out = self.lang_model(
                inputs_embeds=new_input_embeds,
                attention_mask=new_attention_mask,
            )
        
        elif method == 'ptuning':
            if self.prefix_generator is None:
                raise ValueError("Prefix generator is not initialized for 'ptuning_v2' method.")
            
            # 1. Generate the multi-layer prefix from the control vector.
            # This returns a tuple formatted correctly for `past_key_values`.
            past_key_values = self.prefix_generator(control_vec)
            
            # 2. The input to the model is just the original text.
            input_embeds = self.lang_model.model.get_input_embeddings()(input_ids)
            
            # 3. Create the attention mask for the prefix.
            B = control_vec.shape[0]
            num_v_tokens = self.prefix_generator.num_virtual_tokens
            prefix_attention_mask = torch.ones(B, num_v_tokens, dtype=attention_mask.dtype, device=self.device)
            
            # 4. The model's forward pass now needs a modified attention mask that accounts for the prefix.
            # The exact format can depend on the model, but for causal LMs, it's often prepended.
            # We must also pass the prefix through the `past_key_values` argument.
            out = self.lang_model(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask, # Note: some models handle the prefix mask internally when past_key_values is passed
                past_key_values=past_key_values
            )
            
            # The pooling is done on the output corresponding to the original tokens.
            new_attention_mask = attention_mask

        else:
            raise ValueError(f"Unknown injection method: {method}")

        if hasattr(out, 'last_hidden_state') and out.last_hidden_state is not None:
            last_hidden_state = out.last_hidden_state
        else:
            last_hidden_state = out.hidden_states[-1]

        return self.lang_model.default_pool(last_hidden_state, new_attention_mask)
    

    def save(self, save_directory: str):
        import os
        import json
        os.makedirs(save_directory, exist_ok=True)

        config_path = os.path.join(save_directory, "csm_config.json")
        with open(config_path, "w") as f:
            json.dump(self.config.__dict__, f)

        torch.save(self.state_dict(), os.path.join(save_directory, "csm_model.pt"))

    
    @classmethod
    def load(cls, model_dir: str) -> 'CtrlShiftModel':
        import os
        import json

        with open(os.path.join(model_dir, "csm_config.json")) as f:
            config_dict = json.load(f)
            config = CtrlShiftConfig(**config_dict)

        model = cls(config)
        model.lang_model, model.tokenizer, _ = load_lang_model(config.model, device=config.device)

        state_dict = torch.load(os.path.join(model_dir, "csm_model.bin"), map_location=config.device)
        model.load_state_dict(state_dict)

        return model
    

    def train(self, mode: bool = True):
        super().train(mode)
        self.lang_model.eval()
        return self

    def eval(self):
        return self.train(False)


def retrieval_pseudo_rank_loss(
        query_embs: torch.Tensor,
        corpus_embs: torch.Tensor, 
        temp_q2d: float = 0.07, 
        temp_d2q: float = 0.07, 
        query_only: bool = False,
        margin: float = 0.1
        ):
    query_embs = F.normalize(query_embs, dim=-1)
    corpus_embs = F.normalize(corpus_embs, dim=-1)

    sim_matrix = torch.matmul(query_embs, corpus_embs.T) # (B, B)

    if margin > 0.0:
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
        margin_matrix = torch.zeros_like(sim_matrix)
        margin_matrix[labels, labels] = margin
        sim_matrix = sim_matrix - margin_matrix

    sim_matrix_q2d = sim_matrix / temp_q2d
    
    log_probs = F.log_softmax(sim_matrix_q2d, dim=1)
    labels = torch.arange(sim_matrix_q2d.size(0), device=sim_matrix_q2d.device)
    loss_q2d = F.nll_loss(log_probs, labels)

    if query_only:
        return loss_q2d
    else:
        sim_matrix_d2q = sim_matrix.T / temp_d2q
        log_probs_T = F.log_softmax(sim_matrix_d2q, dim=1)
        loss_d2q = F.nll_loss(log_probs_T, labels)
        return (loss_q2d + loss_d2q) / 2


class LatentAttentionPooler(nn.Module):
    """
    Implements the Latent Attention Layer pooling method as described in the paper.
    It uses a trainable latent array to refine token embeddings before a final pooling step.
    This module is designed to be a drop-in component for a language model.
    This is an implement for https://arxiv.org/abs/2405.17428
    """
    def __init__(self, hidden_dim: int, num_latents: int = 512, num_heads: int = 8, mlp_expansion_factor: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_latents = num_latents
        self.num_heads = num_heads

        # 1. Create the trainable latent array (the "dictionary")
        self.latent_array = nn.Parameter(torch.randn(num_latents, hidden_dim))
        nn.init.xavier_uniform_(self.latent_array)

        # 2. The Cross-Attention Layer
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.attention_layernorm = nn.LayerNorm(hidden_dim)

        # 3. The Feed-Forward Network (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * mlp_expansion_factor),
            nn.GELU(),
            nn.Linear(hidden_dim * mlp_expansion_factor, hidden_dim)
        )
        self.mlp_layernorm = nn.LayerNorm(hidden_dim)

    def _mean_pool(self, last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """A helper function for mean pooling."""
        mask = attention_mask.unsqueeze(-1).float()
        masked_hidden = last_hidden_states * mask
        summed = masked_hidden.sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """The main forward pass for the pooling operation."""
        batch_size = hidden_states.shape[0]
        latents_expanded = self.latent_array.unsqueeze(0).expand(batch_size, -1, -1)
        
        # 1. Perform Cross-Attention
        attn_output, _ = self.cross_attention(
            query=hidden_states,
            key=latents_expanded,
            value=latents_expanded
        )
        # 2. Apply first Residual Connection and Layer Normalization
        h = self.attention_layernorm(hidden_states + attn_output)
        # 3. Pass through the MLP
        mlp_output = self.mlp(h)
        # 4. Apply second Residual Connection and Layer Normalization
        processed_hidden_states = self.mlp_layernorm(h + mlp_output)
        # 5. Perform final Mean Pooling
        pooled_embedding = self._mean_pool(processed_hidden_states, attention_mask)
        
        return pooled_embedding