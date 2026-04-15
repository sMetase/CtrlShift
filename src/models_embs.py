from transformers import AutoModel, AutoTokenizer
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from abc import ABC, abstractmethod
import logging
logger = logging.getLogger(f"PoemRec.{__name__}")
from tqdm import tqdm
from peft import PeftModel, PeftConfig

from typing import Tuple, Optional, Dict, List, Union, Any, Literal


models_config = {
    "bge-m3": {
        "name": "BGE-M3",
        "path": "/mnt/host_models/bge-m3",
        "default_pool": 'prepend',
        "batch_size": 1024
    },
    "gte-7b": {
        "name": "gte-Qwen2-7b-instruct",
        "path": "/mnt/host_models/gte_Qwen2-7B-instruct",
        "default_pool": 'attach',
        "batch_size": 256,
        "sp_tokenid": 151643
    },
    "gte-1.5b": {
        "name": "gte-Qwen2-1.5b-instruct",
        "path": "/mnt/host_models/gte_Qwen2-1.5B-instruct",
        "default_pool": 'attach',
        "batch_size": 512
    },
    "qwen3-0.6b": {
        "name": "Qwen3-Embedding-0.6B",
        "path": "/mnt/host_models/Qwen3-Embedding-0.6B",
        "default_pool": 'attach',
        "batch_size": 512,
        "sp_tokenid": 151643
    },
    "qwen3-0.6b-gen": {
        "name": "Qwen3-0.6B",
        "path": "/mnt/host_models/Qwen3-0.6B",
        "default_pool": 'attach',
        "batch_size": 512,
        "sp_tokenid": 151643
    },
    "qwen3-4b": {
        "name": "Qwen3-Embedding-4b",
        "path": "/mnt/host_models/Qwen3-Embedding-4B",
        "default_pool": 'attach',
        "batch_size": 128,
        "sp_tokenid": 151643
    },
    "qwen3-8b": {
        "name": "Qwen3-Embedding-8B",
        "path": "/mnt/host_models/Qwen3-Embedding-8B",
        "default_pool": 'attach',
        "batch_size": 128,
        "sp_tokenid": 151643
    },
    "sfr": {
        "name": "SFR-Embedding-Mistral",
        "path": "/mnt/host_models/SFR-Embedding-Mistral",
        "default_pool": 'attach',
        "batch_size": 128,
    },
    "gemma3-1b-pt": {
        "name": "gemma-3-1b-pt",
        "path": "/mnt/host_models/gemma-3-1b-pt",
        "default_pool": 'attach',
        "batch_size": 256,
    },
    "gemma3-1b-it": {
        "name": "gemma-3-1b-it",
        "path": "/mnt/host_models/gemma-3-1b-it",
        "default_pool": 'attach',
        "batch_size": 256,
    },
    "mistral": {
        "name": "Mistral-7B-Instruct-v0.3",
        "path": "/mnt/host_models/Mistral-7B-Instruct-v0.3",
        "default_pool": 'attach',
        "batch_size": 128,
    },
    "phi": {
        "name": "Phi-4-mini-instruct",
        "path": "/mnt/host_models/Phi-4-mini-instruct",
        "default_pool": 'attach',
        "batch_size": 128,
    },


}

class LangModel(nn.Module, ABC):
    def __init__(self, model_path: str, 
                 device: Union[str, torch.device] = None, 
                 model_config: Dict[str, Any] = None,
                 with_lora: bool = False
                ):
        super().__init__()
        self.model_config = model_config
        self.model_name = model_path.split('/')[-1]
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        try:
            self.tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        except Exception:
            logger.warning("Warning: Could not load Fast Tokenizer. Falling back to slow tokenizer. Offset mapping might not be available.")
            self.tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

        if 'gemma' in self.model_name.lower():
            from transformers import Gemma3ForCausalLM
            base_model = Gemma3ForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(self.device)
            # base_model = Gemma3TextModel.from_pretrained(model_path, trust_remote_code=True).to(self.device)
        else:
            base_model: AutoModel = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(self.device)

        if with_lora:
            logger.info(f"Loaded LoRA adapter from {model_path}")
            self.model: PeftModel = PeftModel.from_pretrained(base_model, "runs/qwen3-0.6b/lora_adapter")
        else:
            self.model = base_model

        self.model.eval()

    def load_adapter(self, adapter_path: str):
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[Adapter Loaded] {adapter_path} -> {type(self.model)}")


    @abstractmethod
    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        pass


    def forward(self, **kargs):
        return self.model.forward(**kargs)
    
    
    @property
    def config(self):
        return self.model.config


    def raw_encode(self, 
                   texts: Union[List[str], str], 
                   batch_size: Optional[int] = None, 
                   max_length: int = 512, 
                   normalized: bool = True, 
                   pooling_method: Literal['mean', 'default'] = 'default',
                   show_progress: bool = False) -> torch.Tensor:
        
        # self.model.eval()
        if batch_size is None:
            batch_size = self.model_config['batch_size']

        input_is_str = False
        if isinstance(texts, str):
            texts = [texts]
            input_is_str = True

        all_embeddings = []
        loop = tqdm(range(0, len(texts), batch_size), desc="Raw Encoding", disable=not show_progress)
        for i in loop:
            batch_texts = texts[i:i + batch_size]
            inputs = self.tokenizer(
                    batch_texts, return_tensors="pt", padding="longest", truncation=True,
                    max_length=max_length, return_attention_mask=True,
                ).to(self.device)
            outputs = self.model(
                input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                output_hidden_states=False, return_dict=True, use_cache=False,
                past_key_values=None, 
            )

            if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
                last_hidden_state_batch_tensor = outputs.last_hidden_state
            else:
                last_hidden_state_batch_tensor = outputs.hidden_states[-1]

            if pooling_method == 'default':
                embeddings = self.default_pool(last_hidden_state_batch_tensor, inputs["attention_mask"])
            else:
                embeddings = self.mean_pool(last_hidden_state_batch_tensor, inputs["attention_mask"])
            if normalized:
                embeddings = F.normalize(embeddings, p=2, dim=-1)
            all_embeddings.append(embeddings.cpu())
        
        embs = torch.cat(all_embeddings, dim=0)

        return embs[0] if input_is_str else embs
    

    def _prepare_char_and_token_inputs_for_poem_span(
            self, 
            texts: List[str], # List of "lctx\tpoem\trctx"
            max_length: Optional[int] = None
    ) -> Tuple[Dict[str, torch.Tensor], List[Tuple[int, int]]]:
        """
        Tokenizes texts and calculates character spans for poems based on '\t' delimiters.
        Returns tokenizer inputs and a list of character (start, end) tuples for poem spans.
        """
        char_spans_batch = []
        for text in texts:
            try:
                parts = text.split('\t')
                if len(parts) == 3: # Expecting lctx, poem, rctx
                    lctx_len = len(parts[0])
                    poem_len = len(parts[1])
                    
                    char_start = lctx_len + 1  # +1 for the first \t
                    char_end = char_start + poem_len
                    
                    if char_start <= char_end : # Valid span (poem can be empty)
                        char_spans_batch.append((char_start, char_end))
                    else: # Should not happen if len(poem) >= 0
                        logger.debug(f"Invalid char span (start >= end) for text: '{text[:100]}...'")
                        char_spans_batch.append((-1, -1))
                else:
                    logger.debug(f"Text does not have 3 parts when split by '\\t': '{text[:100]}...'")
                    char_spans_batch.append((-1, -1))  # Fallback for incorrect format
            except Exception as e:
                logger.warning(f"Error calculating char span for text '{text[:100]}...': {e}")
                char_spans_batch.append((-1, -1))
        
        tokenized_inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding="longest", # Use "longest" for dynamic padding per batch
            truncation=True,
            max_length=max_length or self.tokenizer.model_max_length,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True # Important for skipping special tokens
        ).to(self.device)
        
        return tokenized_inputs, char_spans_batch

    def _get_token_spans_from_char_ranges_batch(
        self,
        offset_mappings_batch: torch.Tensor, 
        char_ranges_batch: List[Tuple[int, int]],
        attention_mask_batch: torch.Tensor,
        special_tokens_mask_batch: torch.Tensor,
        strict: bool = True
    ) -> List[List[int]]:
        batch_token_spans = []
        for i in range(offset_mappings_batch.size(0)): 
            offsets_list_for_item = offset_mappings_batch[i].tolist()
            char_start, char_end = char_ranges_batch[i]
            current_item_attention_mask = attention_mask_batch[i]
            current_item_special_tokens_mask = special_tokens_mask_batch[i]

            if char_start == -1 or char_end == -1: 
                batch_token_spans.append([])
                continue

            token_indices_for_item = []
            for token_idx, (token_char_start, token_char_end) in enumerate(offsets_list_for_item):
                if current_item_attention_mask[token_idx] == 0: # Skip padding
                    continue
                if current_item_special_tokens_mask[token_idx] == 1: # Skip special tokens
                    continue
                if token_char_start >= token_char_end: # Skip invalid offset spans like (0,0) for non-special tokens
                    continue

                if strict: 
                    if token_char_start >= char_start and token_char_end <= char_end:
                        token_indices_for_item.append(token_idx)
                else: 
                    if max(token_char_start, char_start) < min(token_char_end, char_end):
                        token_indices_for_item.append(token_idx)
            batch_token_spans.append(token_indices_for_item)
        return batch_token_spans


    @torch.no_grad()
    def encode_poem_in_context(
        self,
        full_texts: List[str],
        batch_size: Optional[int] = None,
        max_length: int = 512, 
        normalized: bool = False,
        show_progress: bool = False,
        strict_span_detection: bool = True,
        pooling_method: Literal['mean', 'default'] = 'default' 
    ) -> torch.Tensor:
        self.model.eval()
        all_contextual_poem_embeddings_batches = []

        if batch_size is None:
            batch_size = self.model_config['batch_size']
        
        input_is_str = False
        if isinstance(full_texts, str):
            full_texts = [full_texts]
            input_is_str = True

        if not (hasattr(self.tokenizer, 'is_fast') and self.tokenizer.is_fast):
            raise RuntimeError("encode_poem_in_context requires a Fast Tokenizer for offset_mapping.")

        loop = tqdm(range(0, len(full_texts), batch_size), 
                    desc="Encoding Poem in Context (Tab-Delimited, Batched Pool)", disable=not show_progress)

        for i in loop:
            batch_texts = full_texts[i:i + batch_size]
            current_batch_size_actual = len(batch_texts)
            
            inputs, char_spans_batch_list = self._prepare_char_and_token_inputs_for_poem_span(
                batch_texts, max_length=max_length
            )
            
            offset_mappings_batch_tensor = inputs.pop('offset_mapping') 
            attention_mask_batch_tensor = inputs['attention_mask']
            input_ids_batch_tensor = inputs['input_ids']
            special_tokens_mask_batch_tensor = inputs.pop('special_tokens_mask')

            outputs = self.model(
                input_ids=input_ids_batch_tensor, 
                attention_mask=attention_mask_batch_tensor,
                # token_type_ids=inputs.get('token_type_ids'), # If your model uses them
                output_hidden_states=True, return_dict=True
            )

            if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
                last_hidden_state_batch_tensor = outputs.last_hidden_state
            else:
                last_hidden_state_batch_tensor = outputs.hidden_states[-1]

            batch_poem_token_indices_list = self._get_token_spans_from_char_ranges_batch(
                offset_mappings_batch_tensor,
                char_spans_batch_list,
                attention_mask_batch_tensor,
                special_tokens_mask_batch_tensor,
                strict=strict_span_detection
            )
            
            max_poem_token_len_in_batch = 0
            if batch_poem_token_indices_list: 
                max_poem_token_len_in_batch = max(len(indices) if indices else 0 for indices in batch_poem_token_indices_list)
            
            if max_poem_token_len_in_batch == 0: 
                batch_pooled_embs = torch.zeros((current_batch_size_actual, self.config.hidden_size), 
                                                device=self.device, dtype=last_hidden_state_batch_tensor.dtype)
            else:
                padded_poem_hidden_states = torch.zeros(
                    (current_batch_size_actual, max_poem_token_len_in_batch, self.config.hidden_size), 
                    device=self.device, dtype=last_hidden_state_batch_tensor.dtype
                )
                padded_poem_attention_mask = torch.zeros(
                    (current_batch_size_actual, max_poem_token_len_in_batch), 
                    device=self.device, dtype=torch.long
                )

                for j_idx in range(current_batch_size_actual):
                    indices_for_item_poem = batch_poem_token_indices_list[j_idx]
                    if indices_for_item_poem: 
                        num_item_poem_tokens = len(indices_for_item_poem)
                        valid_indices = [idx for idx in indices_for_item_poem if idx < last_hidden_state_batch_tensor.shape[1]]
                        if not valid_indices:
                            logger.warning(f"Item {i*batch_size+j_idx}: No valid token indices for poem after truncation. Original: {indices_for_item_poem}")
                            continue 

                        hs_to_copy = last_hidden_state_batch_tensor[j_idx, valid_indices, :]
                        padded_poem_hidden_states[j_idx, :len(valid_indices), :] = hs_to_copy
                        padded_poem_attention_mask[j_idx, :len(valid_indices)] = 1
                
            if pooling_method == 'mean':
                batch_pooled_embs = self.mean_pool(
                    padded_poem_hidden_states, 
                    padded_poem_attention_mask
                )
            
            elif pooling_method == 'default':
                batch_pooled_embs = self.default_pool(
                    padded_poem_hidden_states, 
                    padded_poem_attention_mask
                )

            if normalized:
                batch_pooled_embs = F.normalize(batch_pooled_embs, p=2, dim=-1)
            all_contextual_poem_embeddings_batches.append(batch_pooled_embs.cpu())

        if not all_contextual_poem_embeddings_batches:
            return torch.empty((0, self.config.hidden_size), device='cpu')
            
        final_embs = torch.cat(all_contextual_poem_embeddings_batches, dim=0)
        return final_embs[0] if input_is_str else final_embs
    

    @staticmethod
    def mean_pool(hidden_states: torch.Tensor,
              attention_mask: torch.Tensor,
              normalized: bool = False) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)

        masked_hidden = hidden_states * mask  # (B, L, D)
        summed = masked_hidden.sum(dim=1)          # (B, D)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts                   # (B, D)

        if normalized:
            pooled = F.normalize(pooled, p=2, dim=1)

        return pooled


    @staticmethod
    def max_pool(hidden_states: torch.Tensor,
             attention_mask: torch.Tensor,
             normalized: bool = False) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).bool()  # (B, L, 1)

        masked_hidden = hidden_states.masked_fill(~mask, float('-inf'))
        pooled, _ = masked_hidden.max(dim=1)  # (B, D)

        pooled[pooled == float('-inf')] = 0.0

        if normalized:
            pooled = F.normalize(pooled, p=2, dim=1)

        return pooled


    @staticmethod
    def special_token_pool(hidden_states: torch.Tensor,
                        input_ids: torch.Tensor,
                        special_token_id: int,
                        normalized: bool = False) -> torch.Tensor:
        B, L, D = hidden_states.size()

        special_mask = (input_ids == special_token_id)  # (B, L)

        has_token = special_mask.any(dim=1)  # (B,)
        fallback_mask = torch.zeros_like(special_mask)
        fallback_mask[:, 0] = 1
        final_mask = torch.where(has_token.unsqueeze(1), special_mask, fallback_mask)  # (B, L)

        final_mask = final_mask.unsqueeze(-1)  # (B, L, 1)

        masked_hidden = hidden_states.masked_fill(~final_mask, float('-inf'))

        pooled, _ = masked_hidden.max(dim=1)  # (B, D)
        pooled[pooled == float('-inf')] = 0.0

        if normalized:
            pooled = F.normalize(pooled, p=2, dim=1)

        return pooled


    @staticmethod
    def cls_token_pool(last_hidden_states: torch.Tensor,
                 attention_mask: torch.Tensor = None,
                 normalized: bool = False) -> torch.Tensor:
        pooled = last_hidden_states[:, 0]
        if normalized:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled


    @staticmethod
    def last_token_pool(last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor,
                        normalized: bool = False) -> torch.Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])

        if left_padding:
            pooled = last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            pooled = last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
        if normalized:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled



class Qwen_gte(LangModel):
    
    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return Qwen_gte.last_token_pool(last_hidden_states, attention_mask)


class BERTCLS(LangModel):

    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return BERTCLS.cls_token_pool(last_hidden_states, attention_mask)
    

class E5(LangModel):
    
    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return E5.mean_pool(last_hidden_states, attention_mask)


class SFR(LangModel):

    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return SFR.last_token_pool(last_hidden_states, attention_mask)


class Gemma3(LangModel):
    
    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return Gemma3.mean_pool(last_hidden_states, attention_mask)
    

class LangModelWithAdapters(LangModel):
    def __init__(self,
                 model_path: str,
                 vae_checkpoint_path: str,
                 device: Optional[Union[str, torch.device]] = None,
                 model_config: Optional[Dict[str, Any]] = None):
        super().__init__()
        from .models_proj import VAEBridge
        from .models_injector import VAEAdapterInjector
        self.model_config = model_config or {}
        self.model_name = model_path.split('/')[-1]
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        self.tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model: AutoModel = AutoModel.from_pretrained(model_path, trust_remote_code=True).to(self.device)
        self.model.eval()
        
        for param in self.model.parameters():
            param.requires_grad = False

        logging.info(f"Loading pre-trained VAE from checkpoint: {vae_checkpoint_path}")

        self.vae = VAEBridge.load_from_checkpoint(
            path=vae_checkpoint_path,
            input_dim=self.model.config.hidden_size,
        ).to(self.device)
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
        logging.info("VAE loaded and frozen.")

        self.adapter_injectors = nn.ModuleList()
        try:
            target_layers = self.model.layers
        except AttributeError:
            raise AttributeError(f"Could not find target layers in `self.model.layers` for {self.model_name}.")

        for i, layer in enumerate(target_layers):
            injector = VAEAdapterInjector(frozen_vae=self.vae)
            self.adapter_injectors.append(injector)
            
            try:
                target_module = layer.self_attn
                target_module.register_forward_hook(injector)
                logging.info(f"Registered LayerSpecificAdapterInjector on layer {i}'s self_attn module.")
            except AttributeError:
                raise AttributeError(f"Could not find `self_attn` in layer {i}. Please adjust hook target.")
    

    def default_pool(self, last_hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor) -> torch.Tensor:
        return LangModel.last_token_pool(last_hidden_states, attention_mask)
        
    
def load_lang_model(model_key: str, device: str = 'cuda', with_lora: bool = False) -> Tuple[LangModel, Dict|None]:
    config_entry = models_config.get(model_key)
    if config_entry is None:
        raise ValueError(f"Model key '{model_key}' not found in models_config, and no path provided.")
    resolved_path = config_entry.get('path', model_key)

    if 'gte' in model_key.lower() or 'qwen' in model_key.lower():
        model = Qwen_gte(resolved_path, device=device, model_config=config_entry, with_lora=with_lora)
    elif 'bge' in model_key.lower():
        model = BERTCLS(resolved_path, device=device, model_config=config_entry, with_lora=with_lora)
    elif 'e5' in model_key.lower() or 'phi' in model_key.lower():
        model = E5(resolved_path, device=device, model_config=config_entry, with_lora=with_lora)
    elif 'sfr' in model_key.lower() or 'mistral' in model_key.lower():
        model = SFR(resolved_path, device=device, model_config=config_entry, with_lora=with_lora)
    elif 'gemma' in model_key.lower():
        model = Gemma3(resolved_path, device=device, model_config=config_entry, with_lora=with_lora)
    else:
        raise ValueError(f"Unknown model type for key: {model_key}")

    return model, config_entry


def load_causal_model(
        model_key: str = 'qwen3-0.6b',
        device: str = 'cuda',
    ) -> Tuple[AutoModel, AutoTokenizer]:

    config_entry = models_config.get(model_key)
    if config_entry is None:
        raise ValueError(f"Model key '{model_key}' not found in models_config, and no path provided.")
    resolved_path = config_entry.get('path', model_key)

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(resolved_path).to(device)
    tokenizer = qwen_tokenizer = AutoTokenizer.from_pretrained(resolved_path)

    return model, tokenizer