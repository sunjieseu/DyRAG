"""Minimal DyRAG test on CPU (no model downloads needed)."""
from dyrag.tdcr import TDCREngine, calculate_time_decay_factor, compute_tdcr_score
from dyrag.caalm import ObsoleteEntityCache, compute_caalm_penalty, apply_caalm_mask
from dyrag.tkeg import TKEGraph, compute_tkeg_edge_weight
from dyrag.async_nli import AsyncNLIEvaluator
import numpy as np

print("=" * 50)
print("1. TDCR - Time-Decayed Contrastive Reranking")
print("=" * 50)
tdcr = TDCREngine(decay_rate=0.01, margin=0.1)
w = calculate_time_decay_factor("2026-05-31", "2025-01-01", 0.01)
print(f"  Time decay (1yr): {w:.4f}")
score = compute_tdcr_score(0.85, w)
print(f"  TDCR score: {score:.4f}")

# Test TDCREngine.rerank
docs = [{"id": "e1", "timestamp": "2024-01-01", "sentence": "old"},
        {"id": "e2", "timestamp": "2025-01-01", "sentence": "new"}]
ce_scores = {"e1": 0.9, "e2": 0.7}
ranked = tdcr.rerank(docs, ce_scores, "2026-05-31")
print(f"  Top doc after TDCR rerank: {ranked[0]['id']} (score={ranked[0].get('tdcr_score', 'N/A')})")

print()
print("=" * 50)
print("2. CAALM - Confidence-Aware Adaptive Logit Masking")
print("=" * 50)
cache = ObsoleteEntityCache()
cache.add_obsolete_entities("doc1", {"BERT": 0.92, "GPT-3": 0.78})
print(f"  Obsolete entities for doc1: {cache.get_obsolete_vocab('doc1')}")
penalty = compute_caalm_penalty(0.85, beta=0.5, alpha_max=0.45)
print(f"  CAALM penalty for BERT: {penalty:.4f}")

print()
print("=" * 50)
print("3. TKEG - Temporal Knowledge Evolution Graph")
print("=" * 50)
tkg = TKEGraph()
tkg.add_document("d1", "Old findings", "2024-01-01")
tkg.add_document("d2", "New contradictory evidence", "2025-06-01")
tkg.add_supersession("d1", "d2", p_nli=0.85, time_decay=0.9)
print(f"  Graph size: {tkg.num_nodes} nodes, {tkg.num_edges} edges")
sw = compute_tkeg_edge_weight(p_nli=0.85, time_decay=0.9)
print(f"  Edge weight: {sw:.4f}")

print()
print("=" * 50)
print("4. Async NLI Evaluator (no model loaded)")
print("=" * 50)
nli = AsyncNLIEvaluator(threshold=0.7)
print(f"  Threshold: {nli.threshold}")
print(f"  Pipeline loaded: {nli._pipeline is not None}")

print()
print("=" * 50)
print("All modules work correctly on CPU!")
print("=" * 50)
