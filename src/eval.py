import json
import torch
import torch.nn.functional as F
import logging
logger = logging.getLogger(f"PoemRec.{__name__}")
import numpy as np
import pandas as pd
from collections import defaultdict
import gc
from typing import Dict, List, Tuple, Any, Literal

from .models_main import CtrlShiftModel
from .data import load_jsonl, load_qrels, _load_dataset


def _compute_all_metrics_from_scores(
    scores_matrix: torch.Tensor, # Shape: (num_queries, num_corpus_docs)
    query_ids: List[str],
    corpus_ids: List[str],
    qrels: Dict[str, Dict[str, int]],
    k: int
) -> Tuple[Dict[str, float], List[int]]:
    """
    Calculates all standard IR metrics and ranks of ground truth documents
    from a pre-computed full score matrix.
    """
    num_queries = scores_matrix.shape[0]
    
    all_gt_ranks_for_queries = [] # Rank of the first GT doc for each query
    per_query_ap = []
    per_query_ndcg_at_k = []
    recalls_at_k = []

    for i in range(num_queries):
        qid = query_ids[i]
        query_scores = scores_matrix[i] # Scores for all docs for this query
        
        relevant_doc_ids_for_this_query = set(
            doc_id for doc_id, relevance in qrels.get(qid, {}).items() if relevance > 0
        )

        if not relevant_doc_ids_for_this_query: # No relevant docs for this query
            all_gt_ranks_for_queries.append(float('inf')) # Or num_corpus_docs + 1
            per_query_ap.append(0.0)
            per_query_ndcg_at_k.append(0.0)
            recalls_at_k.append(0.0)
            continue

        # Get sorted corpus indices by score (higher score = better rank)
        sorted_corpus_indices = torch.argsort(query_scores, descending=True).tolist()
        ranked_corpus_pids_for_this_query = [corpus_ids[idx] for idx in sorted_corpus_indices]

        # Calculate rank of the first GT doc found
        current_gt_rank = float('inf')
        for rank_idx, pid in enumerate(ranked_corpus_pids_for_this_query):
            if pid in relevant_doc_ids_for_this_query:
                current_gt_rank = rank_idx + 1 # 1-based rank
                break
        all_gt_ranks_for_queries.append(current_gt_rank)
        
        # Calculate Average Precision (AP) for this query
        hits, sum_precisions = 0, 0.0
        for rank_idx, pid in enumerate(ranked_corpus_pids_for_this_query):
            if pid in relevant_doc_ids_for_this_query:
                hits += 1
                sum_precisions += hits / (rank_idx + 1)
        per_query_ap.append(sum_precisions / len(relevant_doc_ids_for_this_query) if relevant_doc_ids_for_this_query else 0.0)

        # Calculate NDCG@k for this query
        dcg_at_k = 0.0
        for rank_idx, pid in enumerate(ranked_corpus_pids_for_this_query[:k]):
            if pid in relevant_doc_ids_for_this_query:
                # Assuming relevance is 1 for all relevant docs in this simplified qrels
                relevance_score = qrels[qid].get(pid, 0) # Get actual relevance if stored
                dcg_at_k += relevance_score / np.log2(rank_idx + 2) # rank_idx is 0-based
        
        # Ideal DCG@k (IDCG@k)
        # Sort relevant docs by their actual relevance scores if available, else assume all are 1
        # For simplicity, assuming all relevant docs have relevance 1 here.
        ideal_relevant_count = min(len(relevant_doc_ids_for_this_query), k)
        idcg_at_k = sum(1.0 / np.log2(i + 2) for i in range(ideal_relevant_count))
        per_query_ndcg_at_k.append(dcg_at_k / idcg_at_k if idcg_at_k > 0 else 0.0)

        # Calculate Recall@k for this query
        retrieved_top_k_ids = set(ranked_corpus_pids_for_this_query[:k])
        hits_in_top_k = len(retrieved_top_k_ids.intersection(relevant_doc_ids_for_this_query))
        recalls_at_k.append(hits_in_top_k / len(relevant_doc_ids_for_this_query) if relevant_doc_ids_for_this_query else 0.0)

    # Aggregate metrics
    metrics_summary = {
        f'Recall@{k}': sum(recalls_at_k) / num_queries if num_queries > 0 else 0.0,
        f'NDCG@{k}': sum(per_query_ndcg_at_k) / num_queries if num_queries > 0 else 0.0,
        'MRR': sum(1.0 / r for r in all_gt_ranks_for_queries if r != float('inf')) / num_queries if num_queries > 0 else 0.0,
        'MAP': sum(per_query_ap) / num_queries if num_queries > 0 else 0.0,
    }
    return metrics_summary, all_gt_ranks_for_queries


def _compute_embedding_stats(embeddings: torch.Tensor) -> Dict[str, float]:
    """
    Computes various statistics for a batch of embeddings.
    
    Args:
        embeddings: A 2D tensor of shape (num_embeddings, dim).

    Returns:
        A dictionary containing statistics like norm, value distribution, and cosine similarity.
    """
    if embeddings is None or embeddings.numel() == 0:
        return {}
    
    with torch.no_grad():
        # L2 Norm (magnitude/length) of each vector
        norms = torch.norm(embeddings, p=2, dim=1)
        
        # For performance, sample a subset to calculate inter-embedding cosine similarity
        sample_size = min(2048, embeddings.shape[0])
        if sample_size > 1:
            indices = torch.randperm(embeddings.shape[0], device=embeddings.device)[:sample_size]
            sampled_embs = embeddings[indices]
            # Normalize for cosine similarity calculation
            sampled_embs_normalized = F.normalize(sampled_embs, p=2, dim=1)
            cosine_sim_matrix = torch.matmul(sampled_embs_normalized, sampled_embs_normalized.T)
            # Get the upper triangular part, excluding the diagonal, to avoid self-similarity and duplicates
            triu_indices = torch.triu_indices(sample_size, sample_size, offset=1, device=embeddings.device)
            cosine_sims = cosine_sim_matrix[triu_indices[0], triu_indices[1]]
        else:
            cosine_sims = torch.tensor([0.0], device=embeddings.device)

        stats = {
            'norm_mean': norms.mean().item(),
            'norm_std': norms.std().item(),
            'norm_max': norms.max().item(),
            'norm_min': norms.min().item(),
            'value_mean': embeddings.mean().item(),
            'value_std': embeddings.std().item(),
            'cosine_sim_mean': cosine_sims.mean().item(),
            'cosine_sim_std': cosine_sims.std().item(),
        }
    return stats


def _run_single_evaluation_pass(
    model: Any, # Can be csmModel or LangModel
    query_texts: List[str],
    corpus_texts: List[str],
    query_ids: List[str],
    corpus_ids: List[str],
    qrels: Dict[str, Dict[str, int]],
    k: int,
    batch_size: int,
    device: torch.device,
    use_cpu: bool, # If true, final embeddings and scores will be moved to CPU for metric calculation
    query_encode_method_name: str,
    corpus_encode_method_name: str,
    autocast_enabled: bool = False,
    return_full_scores: bool = False 
) -> Tuple[Dict[str, float], List[int], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs a single pass of evaluation: encoding, scoring, ranking, and metric calculation.
    Returns metrics dictionary, list of all ground truth ranks, query embeddings, 
    document embeddings, and optionally the full score matrix.
    """
    model.eval()
    query_embs_on_compute_device, doc_embs_on_compute_device = None, None 
    all_doc_scores_matrix_on_compute_device = torch.empty(0, device=device)

    with torch.no_grad():
        query_encode_fn = getattr(model, query_encode_method_name)
        corpus_encode_fn = getattr(model, corpus_encode_method_name)
        
        logger.debug(
            f"Encoding queries using {query_encode_method_name} "
            f"with autocast {'enabled' if autocast_enabled else 'disabled'} on device type {device.type}..."
        )
        query_embs_on_compute_device = query_encode_fn(query_texts, batch_size=batch_size).to(device)
        
        logger.debug(
            f"Encoding corpus using {corpus_encode_method_name} "
            f"with autocast {'enabled' if autocast_enabled else 'disabled'} on device type {device.type}..."
        )
        doc_embs_on_compute_device = corpus_encode_fn(corpus_texts, batch_size=batch_size).to(device)

        query_stats = _compute_embedding_stats(query_embs_on_compute_device)
        doc_stats = _compute_embedding_stats(doc_embs_on_compute_device)
        
        prefixed_query_stats = {f"stats/query_{key}": val for key, val in query_stats.items()}
        prefixed_doc_stats = {f"stats/doc_{key}": val for key, val in doc_stats.items()}

        logger.debug("Computing full scores matrix...")
        all_doc_scores_matrix_on_compute_device = torch.matmul(
            query_embs_on_compute_device, doc_embs_on_compute_device.T
        )
        
        # For metric calculation, often done on CPU with Python lists/dicts for qrels
        scores_matrix_for_metrics = all_doc_scores_matrix_on_compute_device.cpu()

        logger.debug("Calculating metrics and ranks from scores...")
        metrics, all_ranks_gt = _compute_all_metrics_from_scores(
            scores_matrix=scores_matrix_for_metrics, qrels=qrels, query_ids=query_ids, corpus_ids=corpus_ids, k=k
        )

        metrics.update(prefixed_query_stats)
        metrics.update(prefixed_doc_stats)
        
        # Decide what to return for embeddings (on compute device or CPU)
        # The `use_cpu` flag from the original function seemed to imply final storage on CPU.
        # Let's stick to returning them on their compute device unless explicitly moved for metrics.
        # The `all_doc_scores_matrix` will be returned on its compute device if requested.
        
        final_query_embs = query_embs_on_compute_device
        final_doc_embs = doc_embs_on_compute_device
        final_scores_matrix = all_doc_scores_matrix_on_compute_device if return_full_scores else torch.empty(0, device=device)

        if use_cpu: # If original intent was to move final embs to CPU
            final_query_embs = final_query_embs.cpu()
            final_doc_embs = final_doc_embs.cpu()
            if return_full_scores:
                 final_scores_matrix = final_scores_matrix.cpu()
        
    return metrics, all_ranks_gt, final_query_embs, final_doc_embs, final_scores_matrix


def evaluate(
    csm: CtrlShiftModel,
    dataset: str,
    split: Literal['train', 'val', 'test'],
    k: int, 
    device: str, 
    batch_size: int = 256, 
    use_cpu: bool = True,
    query_encode_method: str = "encode_queries", # Default for csm-like models
    corpus_encode_method: str = "encode_corpus", # Default for csm-like models
    autocast_flag: bool = False
):
    """
    Evaluates a single given model.
    """
    eval_device = torch.device(device)
    
    logger.info(f"[Single Eval] Loading evaluation data for model: {type(csm).__name__}...")

    dataset_info = _load_dataset(split=split, dataset=dataset)
    queries=dataset_info["queries"]
    corpus=dataset_info["corpus"]
    qrels=dataset_info["labels"]
    query_ids, query_texts = zip(*queries.items())
    query_ids = list(query_ids)
    query_texts = list(query_texts)
    corpus_ids, corpus_texts = zip(*corpus.items())
    corpus_ids = list(corpus_ids)
    corpus_texts = list(corpus_texts)

    logger.info(f"[Single Eval] Running evaluation pipeline for {type(csm).__name__}...")
    metrics, _, query_embs, doc_embs, _ = _run_single_evaluation_pass( 
        model=csm,
        query_texts=query_texts,
        corpus_texts=corpus_texts,
        query_ids=query_ids,
        corpus_ids=corpus_ids,
        qrels=qrels,
        k=k,
        batch_size=batch_size,
        device=eval_device,
        use_cpu=use_cpu,
        query_encode_method_name=query_encode_method,
        corpus_encode_method_name=corpus_encode_method,
        autocast_enabled=autocast_flag,
        return_full_scores=False # Not needed for single model eval without fusion
    )
    
    del query_embs, doc_embs 
    if eval_device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()

    logger.info(f"Evaluation results for {type(csm).__name__}:")
    for key, val in metrics.items():
        logger.info(f"  {key}: {val:.4f}")
    return metrics


def evaluate_with_baseline_compare(
    csm: Any, 
    dataset: str,
    split: Literal['train', 'val', 'test'],
    k: int, 
    device: str, # Device string e.g. "cuda", "cpu"
    batch_size: int = 256, 
    use_cpu: bool = True, 
    # Fusion parameters
    fusion_type: Literal['weighted_sum', 'rrf', 'combmnz'] = 'rrf', 
    csm_weight: float = 0.8, 
    rrf_k_smooth: int = 5
):
    """
    Evaluates csm against a Raw LM baseline, computes comparison metrics,
    and also evaluates fused results.
    """
    eval_device = torch.device(device)
    
    logger.info("[Eval] Loading evaluation data...")

    dataset_info = _load_dataset(split=split, dataset=dataset)
    queries=dataset_info["queries"]
    corpus=dataset_info["corpus"]
    qrels=dataset_info["labels"]
    query_ids, query_texts = zip(*queries.items())
    query_ids = list(query_ids)
    query_texts = list(query_texts)
    corpus_ids, corpus_texts = zip(*corpus.items())
    corpus_ids = list(corpus_ids)
    corpus_texts = list(corpus_texts)

    num_queries = len(query_ids)
    num_corpus_docs = len(corpus_ids)

    # csm Evaluation - Get full scores
    logger.info("[csm] Running evaluation pipeline...")
    csm_metrics, csm_ranks_gt, _, _, csm_all_doc_scores = _run_single_evaluation_pass(
        model=csm, query_texts=query_texts, corpus_texts=corpus_texts,
        query_ids=query_ids, corpus_ids=corpus_ids, qrels=qrels, k=k,
        batch_size=batch_size, device=eval_device, use_cpu=use_cpu,
        query_encode_method_name="encode_queries", 
        corpus_encode_method_name="encode_corpus",
        autocast_enabled=False, 
        return_full_scores=True
    )
    # Ranks are 1-based from _compute_all_metrics_from_scores
    hits_csm = {query_ids[i] for i, r_gt in enumerate(csm_ranks_gt) if r_gt <= k and r_gt != float('inf')} 
    
    if eval_device.type == 'cuda': torch.cuda.empty_cache(); gc.collect()

    # Raw LM (Baseline) Evaluation - Get full scores
    logger.info("[Raw LM] Running evaluation pipeline...")
    raw_metrics, raw_ranks_gt, _, _, raw_all_doc_scores = _run_single_evaluation_pass(
        model=csm.lang_model, query_texts=query_texts, corpus_texts=corpus_texts,
        query_ids=query_ids, corpus_ids=corpus_ids, qrels=qrels, k=k,
        batch_size=batch_size, device=eval_device, use_cpu=use_cpu,
        query_encode_method_name="raw_encode", corpus_encode_method_name="raw_encode",
        autocast_enabled=(eval_device.type == 'cuda' or eval_device.type == 'mps'),
        return_full_scores=True
    )
    hits_raw = {query_ids[i] for i, r_gt in enumerate(raw_ranks_gt) if r_gt <= k and r_gt != float('inf')}

    if eval_device.type == 'cuda': torch.cuda.empty_cache(); gc.collect()

    # --- Fusion Logic ---
    logger.info(f"[Fusion] Performing fusion using type: {fusion_type}...")
    # Ensure scores are on CPU for fusion and subsequent metric calculation
    csm_all_doc_scores_cpu = csm_all_doc_scores.cpu()
    raw_all_doc_scores_cpu = raw_all_doc_scores.cpu()
    
    fused_scores_matrix_cpu = torch.zeros((num_queries, num_corpus_docs), device='cpu')

    if fusion_type == 'weighted_sum':
        fused_scores_matrix_cpu = (csm_weight * csm_all_doc_scores_cpu +
                                   (1 - csm_weight) * raw_all_doc_scores_cpu)
    
    elif fusion_type == 'rrf':
        # Ranks are 0-indexed from double argsort
        csm_doc_ranks_0idx = torch.argsort(torch.argsort(csm_all_doc_scores_cpu, dim=1, descending=True), dim=1, descending=False)
        raw_doc_ranks_0idx = torch.argsort(torch.argsort(raw_all_doc_scores_cpu, dim=1, descending=True), dim=1, descending=False)
        
        fused_scores_matrix_cpu = 1.0 * (1.0 / (rrf_k_smooth + csm_doc_ranks_0idx + 1)) + \
                                  0.32 * (1.0 / (rrf_k_smooth + raw_doc_ranks_0idx + 1))
    
    elif fusion_type == 'combmnz':
        # 1. 归一化得分 (Min-Max 归一化)
        def min_max_normalize(scores):
            min_scores = torch.min(scores, dim=1, keepdim=True)[0]
            max_scores = torch.max(scores, dim=1, keepdim=True)[0]
            # 避免除以零
            denom = max_scores - min_scores
            denom = torch.where(denom == 0, torch.ones_like(denom), denom)  # 若最大值=最小值，设分母为1
            normalized_scores = (scores - min_scores) / denom
            return normalized_scores

        norm_csm_scores = min_max_normalize(csm_all_doc_scores_cpu)
        norm_raw_scores = min_max_normalize(raw_all_doc_scores_cpu)

        # 2. 判断文档是否出现在排名中（假设得分 > 0 为有效结果）
        # 或者可以根据 top-K 截断（例如 K=50）
        score_threshold = 0.0  # 可根据数据调整
        csm_valid = (csm_all_doc_scores_cpu > score_threshold).float()  # 1 if valid, 0 otherwise
        raw_valid = (raw_all_doc_scores_cpu > score_threshold).float()  # 1 if valid, 0 otherwise

        # 3. 计算 n_d（文档出现在多少模型中）
        n_d = csm_valid + raw_valid  # Shape: (num_queries, num_corpus_docs)

        # 4. CombMNZ 融合：n_d * (w_csm * norm_csm + w_raw * norm_raw)
        fused_scores_matrix_cpu = n_d * (1.0 * norm_csm_scores + 0.32 * norm_raw_scores)

    else:
        logger.warning(f"Unknown fusion_type: {fusion_type}. Skipping fusion.")
        fused_scores_matrix_cpu = None 

    fused_metrics = {}
    fused_ranks_gt_list = []
    hits_fused = set()
    if fused_scores_matrix_cpu is not None:
        logger.info(f"[Fusion] Calculating metrics for fused results ({fusion_type})...")
        fused_metrics, fused_ranks_gt_list = _compute_all_metrics_from_scores(
            scores_matrix=fused_scores_matrix_cpu, qrels=qrels, query_ids=query_ids, corpus_ids=corpus_ids, k=k
        )
        hits_fused = {query_ids[i] for i, r_gt in enumerate(fused_ranks_gt_list) if r_gt <= k and r_gt != float('inf')}

    # === Hit Coverage Analysis ===
    union_hits = hits_raw | hits_csm
    overlap_hits = hits_raw & hits_csm
    only_raw = hits_raw - hits_csm
    only_csm = hits_csm - hits_raw

    final_results = {}
    for key_metric, val_metric in csm_metrics.items(): final_results[f'csm/{key_metric}'] = val_metric
    for key_metric, val_metric in raw_metrics.items(): final_results[f'raw/{key_metric}'] = val_metric
    if fused_metrics:
        for key_metric, val_metric in fused_metrics.items():
            final_results[f'fused_{fusion_type}/{key_metric}'] = val_metric

    final_results.update({
        'coverage/total_queries': len(query_ids), 'coverage/csm_hits': len(hits_csm),
        'coverage/raw_hits': len(hits_raw), 'coverage/only_raw': len(only_raw),
        'coverage/only_csm': len(only_csm), 'coverage/overlap': len(overlap_hits),
        'coverage/union': len(union_hits),
    })
    if fused_metrics: final_results[f'coverage/fused_{fusion_type}_hits'] = len(hits_fused)

    logger.info("Combined evaluation results (including fusion):")
    for res_key, res_val in final_results.items():
        log_val = f"{res_val:.4f}" if isinstance(res_val, float) else res_val
        logger.info(f"{res_key}: {log_val}")
        
    return final_results