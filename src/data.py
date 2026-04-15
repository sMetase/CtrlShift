import torch
device = 'cuda'
import json
import pandas as pd
from collections import defaultdict
import os
from transformers import AutoTokenizer


import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Set, Union, Tuple
import logging
logger = logging.getLogger(f"PoemRec.{__name__}")
from tqdm import tqdm

from .models_embs import LangModel, load_lang_model


def load_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def load_qrels(path):
    with open(path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()

    has_header = first_line.lower().startswith("query") or "relevance" in first_line.lower()

    df = pd.read_csv(
        path,
        sep='\t',
        header=0 if has_header else None,
        names=['query_id', 'iter', 'doc_id', 'relevance'],
        dtype={'query_id': str, 'doc_id': str, 'relevance': int}
    )

    qrels = defaultdict(dict)
    for _, row in df.iterrows():
        if row['relevance'] > 0:
            qrels[row['query_id']][row['doc_id']] = row['relevance']
    return dict(qrels)


def get_dataset_fullname(dataset_name: str) -> str:
    if dataset_name in ['ancient_chinese', 'english', 'modern_chinese']:
            return  f'quoter/{dataset_name}'
    else:
        return dataset_name


class PoetryRetrievalDataset(Dataset):
    def __init__(
        self,
        queries: Dict[str, str],
        corpus: Dict[str, str],
        labels: Dict[str, Dict[str, int]],
        raw_texts_vecs: Dict[str, torch.Tensor] = None,
        tokenizer: AutoTokenizer = None,
        tokenizer_batch_size: int = 512,
        max_length: int = 512
    ):
        self.queries = queries
        self.corpus = corpus
        self.labels = labels
        self.raw_texts_vecs = raw_texts_vecs
        self.tokenizer = tokenizer
        self.vecs = True if raw_texts_vecs is not None else False

        self.data = []

        for qid in queries:
            if qid not in labels:
                logger.warning(f"qid {qid} not find in labels")
                continue

            for cid, rel in labels[qid].items():
                if rel <= 0:
                    continue
                if cid not in corpus:
                    logger.warning(f"cid {cid} not find in corpus")
                    continue
                if raw_texts_vecs is not None and qid not in raw_texts_vecs:
                    logger.warning(f"qid {qid} not find in vecs_bank")
                    continue

                self.data.append((qid, cid))
        
        self.query_tokenized = {}
        self.corpus_tokenized = {}

        if self.tokenizer:
            logger.info("Tokenizing queries...")
            self.query_tokenized = self._batch_tokenize(self.queries, tokenizer_batch_size, max_length)

            logger.info("Tokenizing corpus...")
            self.corpus_tokenized = self._batch_tokenize(self.corpus, tokenizer_batch_size, max_length)
        

    def _batch_tokenize(self, text_dict: Dict[str, str], batch_size: int, max_length: int, show_progress: bool = False):
        keys = list(text_dict.keys())
        texts = list(text_dict.values())
        tokenized_map = {}

        for i in tqdm(range(0, len(texts), batch_size), desc="Tokenizing", disable= not show_progress):
            batch_keys = keys[i: i + batch_size]
            batch_texts = texts[i: i + batch_size]
            batch_tokens = self.tokenizer(
                batch_texts,
                padding='max_length',
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            for j, key in enumerate(batch_keys):
                tokenized_map[key] = {k: v[j] for k, v in batch_tokens.items()}

        return tokenized_map


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        qid, cid = self.data[idx]
        return {
            "query_id": qid,
            "query_text": self.queries[qid],
            "query_tokens": self.query_tokenized.get(qid, None),
            "corpus_id": cid,
            "corpus_text": self.corpus[cid],
            "corpus_tokens": self.corpus_tokenized.get(cid, None),
            "vec": self.raw_texts_vecs[qid] if self.vecs else None,
        }


def preprocess_raw_data(dataset_name: str):
    if 'quoter' in dataset_name:
        from ..data.quoter.preprocess import get_std_data, quoter_dataset_meta
        for meta in quoter_dataset_meta:
                logger.info(f"Processing {meta['name']} dataset...")
                get_std_data(
                    data_path=meta['data_path'],
                    val_split_idx=meta['val_split_idx'],
                    test_split_idx=meta['test_split_idx'],
                )
                logger.info("All datasets processed successfully.")


def _load_dataset(split: str, 
                  dataset: str, 
                  embedder: LangModel = None, 
                  cal_shift: bool = False,
                  filter_corpus_by_qrels: bool = True,
                  ) -> Dict[str, Any]:
    if dataset.lower() == "msmacro":
        base_dir = f"./data/{dataset}"
        query_path = os.path.join(base_dir, f"queries.{split}.tsv")
        corpus_path = os.path.join(base_dir, "collection.tsv")
        filtered_corpus_path = os.path.join(base_dir, f"collection.filtered.{split}.tsv")
        qrels_path = os.path.join(base_dir, f"qrels.{split}.tsv")

        queries_dict, queries_raw_dict = {}, {}
        with open(query_path, 'r', encoding='utf-8') as f:
            for line in f:
                qid, query = line.strip().split('\t')
                
                queries_dict[qid] = query
                queries_raw_dict[qid] = query
    
        labels = load_qrels(qrels_path)

        relevant_doc_ids = set()
        if filter_corpus_by_qrels:
            for rels in labels.values():
                relevant_doc_ids.update(rels.keys())

        corpus_dict = {}

        if filter_corpus_by_qrels and os.path.exists(filtered_corpus_path):
            logger.info(f"[INFO] Loading filtered corpus from {filtered_corpus_path}")
            with open(filtered_corpus_path, 'r', encoding='utf-8') as f:
                for line in f:
                    pid, passage = line.strip().split('\t', 1)
                    corpus_dict[pid] = passage
        else:
            logger.info("[INFO] Filtering corpus from original collection...")
            with open(corpus_path, 'r', encoding='utf-8') as fin:
                with open(filtered_corpus_path, 'w', encoding='utf-8') if filter_corpus_by_qrels else open(os.devnull, 'w') as fout:
                    for line in fin:
                        pid, passage = line.strip().split('\t', 1)
                        if not filter_corpus_by_qrels or pid in relevant_doc_ids:
                            corpus_dict[pid] = passage
                            if filter_corpus_by_qrels:
                                fout.write(f"{pid}\t{passage}\n")

        full_vec_dict = None

    else:
        query_path = f"./data/{dataset}/queries_{split}.jsonl"
        corpus_path = f'data/{dataset}/corpus.jsonl'
        qrels_path = f"data/{dataset}/qrels_{split}.tsv"

        if not all(os.path.exists(p) for p in [query_path, corpus_path, qrels_path]):
            logger.info("Preprocessed dataset not found. Starting preprocessing...")
            preprocess_raw_data(dataset_split=dataset)

        queries_raw_dict = {}
        queries_dict = {}
        with open(query_path, 'r', encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                queries_dict[obj['_id']] = obj['text']
                queries_raw_dict[obj['_id']] = obj['raw_text']

        corpus_dict = {}
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                obj = json.loads(line)
                corpus_dict[obj['_id']] = obj['text']

        labels = load_qrels(qrels_path)

        context = []
        full_vec_list = []

        for qid in queries_dict:
            q_raw_text = queries_raw_dict[qid]
            if qid not in labels:
                logger.warning(f"Not find {qid}: {q_raw_text} labels")
                continue

            context.append(q_raw_text)
            full_vec_list.append(qid)

        raw_text_vecs = None
        if cal_shift:
            if embedder is None:
                logger.error("No embedder...")
            raw_text_vecs = embedder.encode_poem_in_context(full_texts=context, show_progress=True, batch_size=128)

            assert len(raw_text_vecs) == len(full_vec_list), "Mismatch between encoded vectors and (qid, cid) pairs."
            full_vec_dict: Dict[str, torch.Tensor] = {
                key: raw_text_vecs[i] for i, key in enumerate(full_vec_list)
            }

    return {
        "queries": queries_dict,
        "corpus": corpus_dict,
        "labels": labels,
        "raw_texts_vecs": full_vec_dict if cal_shift else None
    }


def prepare_cached_dataset(
        model: str | LangModel,
        dataset_name: str = 'quoter/ancient_chinese', 
        splits: list = ['train'], 
        force_reload: bool = False
    ) -> Dict[str, PoetryRetrievalDataset]:
    if isinstance(model, str):
        model, _ = load_lang_model(model)
    _model_name = model.model_name
    cache_dir = f'save/cache/{_model_name}/{dataset_name}'
    
    os.makedirs(cache_dir, exist_ok=True)

    datasets = {}
    for split in splits:
        cache_path = os.path.join(cache_dir, f'dataset_{split}.pt')
        if os.path.exists(cache_path) and not force_reload:
            logger.info(f"[INFO] Loading cached dataset from {cache_path}")
            dataset = torch.load(cache_path, weights_only=False)
        else:
            logger.info(f"[INFO] {'Regenerating' if os.path.exists(cache_path) else 'Generating'} dataset for split: {split}")
            dataset_info = _load_dataset(split=split, dataset=dataset_name, embedder=model, cal_shift=True)
            dataset = PoetryRetrievalDataset(
                queries=dataset_info["queries"],
                corpus=dataset_info["corpus"],
                labels=dataset_info["labels"],
                raw_texts_vecs=dataset_info['raw_texts_vecs'],
                # tokenizer=model.tokenizer
            )
            torch.save(dataset, cache_path)
            logger.info(f"[INFO] Saved dataset to {cache_path}")
        datasets[split] = dataset

    return datasets