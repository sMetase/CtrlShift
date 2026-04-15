import torch
import logging

from .models_embs import load_causal_model

from torch import Tensor
from typing import List, Dict, Any
from pprint import pprint

class VectorInterpreter():
    def __init__(
            self,
            model_name: str = 'qwen3-0.6b',
            device: str = 'cuda',
            ctrlshift_ckpt: str = None,
        ):
        self.model, self.tokenizer = load_causal_model(model_key=model_name, device=device)
        self.device = device

        self.csm = None
        self.lang_model = None
        if ctrlshift_ckpt is not None:
            from train import CtrlShift
            _csm = CtrlShift.load_from_checkpoint(ctrlshift_ckpt)
            self.csm = _csm.csm
            self.lang_model = self.csm.lang_model
        
        if self.lang_model is None:
            from .models_embs import load_lang_model
            self.lang_model, _ = load_lang_model(model_key=model_name)
    
    def get_interperetaion(self, vector: Tensor, k: int = 20) -> List[List[Dict[str, Any]]]:
        logits = self.model.lm_head(vector.to(self.device))  # shape: [batch_size, vocab_size]

        topk = torch.topk(logits, k=k, dim=-1)

        values = topk.values  # shape: [batch_size, k]
        indices = topk.indices  # shape: [batch_size, k]

        res = []
        for i in range(logits.size(0)):
            item = []
            for j in range(values.size(1)):
                tmp = {}
                score = values[i, j]
                idx = indices[i, j]
                # print(f"  Token ID: {idx.item()}, Token: {qwen_tokenizer.decode(idx.item())} Logit: {score.item():.4f}")
                # print(f"{j+1}: {self.tokenizer.decode(idx.item())}")
                tmp['token_id'] = idx.item()
                tmp['token'] =  self.tokenizer.decode(idx.item())
                tmp['logit'] = score.item()
                tmp['rank'] = f"Top_{j+1}"
                item.append(tmp)
            res.append(item)
        
        return res

    def comparison(self, text: str, k: int = 20):
        if self.csm is None:
            raise ModuleNotFoundError("CtrlShift model not found")
        csm_vec = self.csm.encode(texts=text, inference=True).to(self.device)
        raw_vec = self.lang_model.raw_encode(texts=text).to(self.device)

        res = self.get_interperetaion(torch.stack([raw_vec, csm_vec]), k=k)

        raw_res, csm_res = res[0], res[1]
        print("RawModel:")
        pprint(raw_res)
        print("\nCtrlShift:")
        pprint(csm_res)


    def raw_meaning(self, prompt: str, use_std_prompt: bool=True, k: int=100):
        if self.lang_model is None:
            raise ModuleNotFoundError("Lang model not found")
        if use_std_prompt:
            prompt = prompt
        emb = self.lang_model.raw_encode(texts=prompt)
        res = self.get_interperetaion(torch.stack([emb]), k=k)[0]
        pprint(res)


    def shift_debug(self, query: str, k: int = 100):
        if self.lang_model is None:
            raise ModuleNotFoundError("Lang model not found")
        emb = self.lang_model.encode_poem_in_context(full_texts=query)
        res = self.get_interperetaion(torch.stack([emb]), k=k)[0]
        pprint(res)