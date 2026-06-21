import math
import datetime
from typing import Dict, List, Optional, Tuple
from ._utils import logger


def compute_epd_weight(
    doc_timestamp: str,
    query_timestamp: str,
    decay_rate: float,
    path_influences: List[float],
    path_time_deltas: List[float],
) -> float:
    """w_EPD = exp(-lambda * Sum_path(path_influence * delta_t_path))

    Epistemic Propagation Decay: graph-topology-aware temporal decay.
    Instead of treating documents as isolated time points, EPD aggregates
    causal influence from ALL supersession paths in the TKEG that pass
    through this document. Path influence reflects NLI contradiction strength;
    path time delta reflects chronological separation.

    This implements the EPD formula where causal perturbation propagates
    along directed edges in the Temporal Knowledge Evolution Graph.
    The document's epistemic validity decays proportionally to the
    aggregated contradictory evidence traversing through it.

    Args:
        doc_timestamp: Document ingestion timestamp (ISO format)
        query_timestamp: Query temporal anchor
        decay_rate: Lambda, factual supersession intensity
        path_influences: List of path_influence = product of NLI probabilities along path
        path_time_deltas: List of delta_t_path = time difference along each path

    Returns:
        EPD weight in [0, 1], where 1 means no epistemic challenge received
    """
    if not doc_timestamp or doc_timestamp == "static":
        return 1.0

    if not path_influences or not path_time_deltas:
        try:
            def _parse(ts: str) -> datetime.datetime:
                if len(ts) == 4:
                    return datetime.datetime(int(ts), 1, 1)
                elif len(ts) == 7:
                    y, m = ts.split("-")
                    return datetime.datetime(int(y), int(m), 1)
                elif len(ts) == 10:
                    y, m, d = ts.split("-")
                    return datetime.datetime(int(y), int(m), int(d))
                from dateutil import parser as dp

                return dp.parse(ts)

            t_curr = _parse(query_timestamp)
            t_i = _parse(doc_timestamp)
            delta_days = (t_curr - t_i).days
            if delta_days <= 0:
                return 1.0
            return math.exp(-decay_rate * delta_days)
        except Exception:
            return 1.0

    aggregated = sum(inf * dt for inf, dt in zip(path_influences, path_time_deltas))
    return math.exp(-decay_rate * aggregated)


def calculate_time_decay_factor(current_time: str, document_time: str, decay_rate: float = 0.01) -> float:
    """w(t_i) = exp(-lambda * (t_curr - t_i))

    Exponential survival function from Poisson point process framework.
    Represents probability that a factual statement remains unchallenged
    over interval delta_t = t_curr - t_i.

    Args:
        current_time: Query time anchor (ISO format YYYY-MM-DD)
        document_time: Document ingestion timestamp
        decay_rate: Lambda, factual supersession intensity

    Returns:
        Time-decay weight in [0, 1]
    """
    if not document_time or document_time == "static":
        return 1.0

    try:
        def _parse(ts: str) -> datetime.datetime:
            if len(ts) == 4:
                return datetime.datetime(int(ts), 1, 1)
            elif len(ts) == 7:
                y, m = ts.split('-')
                return datetime.datetime(int(y), int(m), 1)
            elif len(ts) == 10:
                y, m, d = ts.split('-')
                return datetime.datetime(int(y), int(m), int(d))
            from dateutil import parser as dp
            return dp.parse(ts)

        t_curr = _parse(current_time)
        t_i = _parse(document_time)
        delta_days = (t_curr - t_i).days

        if delta_days <= 0:
            return 1.0

        return math.exp(-decay_rate * delta_days)

    except Exception as e:
        logger.warning(f"Time decay calc failed: {e}")
        return 1.0


def compute_tdcr_score(semantic_score: float, time_decay_factor: float, retraction_mask: int = 1) -> float:
    """s_tilde_i = s_i * w(t_i) * Omega(v_i)

    Joint probability P(Relevant ∩ Valid | q, c_i, delta_t).

    Args:
        semantic_score: Cross-encoder relevance logit s_i
        time_decay_factor: w(t_i) from exponential survival
        retraction_mask: Omega(v_i) ∈ {0, 1}

    Returns:
        Temporally adjusted relevance score
    """
    return semantic_score * time_decay_factor * retraction_mask


def compute_tdcr_margin_loss(newer_score: float, older_score: float, margin: float = 0.1) -> float:
    """L_TDCR = max(0, gamma - s_tilde_new + s_tilde_old)

    Ensures chronological successor dominates predecessor by at least margin gamma.
    Gradient computation restricted to topologically linked pairs avoids
    catastrophic forgetting of stable background knowledge.

    Args:
        newer_score: TDCR score of successor document
        older_score: TDCR score of predecessor document
        margin: Soft-margin gamma

    Returns:
        Margin loss (0 if satisfied, positive otherwise)
    """
    return max(0.0, margin - newer_score + older_score)


class TDCREngine:
    """Time-Decayed Contrastive Reranking engine with EPD support.

    Integrates cross-encoder semantic scores with exponential time decay
    and graph-topology-aware epistemic propagation decay (EPD).
    Operates on candidate document sets during inference.
    """

    def __init__(self, decay_rate: float = 0.01, margin: float = 0.1, enable_margin_loss: bool = False):
        self.decay_rate = decay_rate
        self.margin = margin
        self.enable_margin_loss = enable_margin_loss

    def score_document(self, semantic_score: float, document_time: str,
                       query_time: str, retraction_mask: int = 1) -> float:
        """Score a single document with full TDCR adjustment."""
        w = calculate_time_decay_factor(query_time, document_time, self.decay_rate)
        return compute_tdcr_score(semantic_score, w, retraction_mask)

    def score_document_epd(
        self,
        semantic_score: float,
        document_time: str,
        query_time: str,
        path_influences: List[float],
        path_time_deltas: List[float],
        retraction_mask: int = 1,
    ) -> float:
        """Score a single document using graph-topology-aware EPD.

        EPD generalizes simple time decay by summing causal influence
        along all supersession paths traversing the document.
        When path data is unavailable, falls back to naive time decay.

        Args:
            semantic_score: Cross-encoder relevance logit s_i
            document_time: Document ingestion timestamp
            query_time: Query temporal anchor
            path_influences: NLI path influence values from TKEG
            path_time_deltas: Time deltas for each supersession path
            retraction_mask: Omega(v_i) ∈ {0, 1}

        Returns:
            EPD-adjusted relevance score
        """
        w_epd = compute_epd_weight(
            document_time, query_time, self.decay_rate,
            path_influences, path_time_deltas,
        )
        return compute_tdcr_score(semantic_score, w_epd, retraction_mask)

    def rerank(self, documents: List[Dict], cross_encoder_scores: Dict[str, float],
               query_time: str, obsolete_vocab: Optional[Dict[str, float]] = None) -> List[Dict]:
        """Rerank documents using TDCR scores.

        Args:
            documents: List of event dicts with 'id', 'timestamp', 'sentence'
            cross_encoder_scores: {event_id: semantic_score}
            query_time: ISO timestamp for decay anchor
            obsolete_vocab: {entity_or_id: p_nli} for retraction masking

        Returns:
            Documents sorted by TDCR score descending
        """
        mask_map = set(obsolete_vocab.keys()) if obsolete_vocab else set()

        for doc in documents:
            doc_id = doc.get("id", "")
            semantic_score = cross_encoder_scores.get(doc_id, 0.5)
            doc_time = doc.get("timestamp", "static")

            retraction_mask = 0 if doc_id in mask_map else 1

            tdcr = self.score_document(semantic_score, doc_time, query_time, retraction_mask)
            doc["_tdcr_score"] = tdcr
            doc["_semantic_score"] = semantic_score
            doc["_time_decay"] = calculate_time_decay_factor(query_time, doc_time, self.decay_rate)
            doc["_retraction_mask"] = retraction_mask

        if self.enable_margin_loss and len(documents) >= 2:
            sorted_by_time = sorted(documents, key=lambda d: d.get("timestamp", "0"))
            total_loss = 0.0
            for i in range(len(sorted_by_time) - 1):
                newer = sorted_by_time[i + 1]
                older = sorted_by_time[i]
                loss = compute_tdcr_margin_loss(
                    newer.get("_tdcr_score", 0), older.get("_tdcr_score", 0), self.margin
                )
                total_loss += loss
            if total_loss > 0:
                logger.info(f"TDCR margin loss on this set: {total_loss:.4f}")

        return sorted(documents, key=lambda d: d.get("_tdcr_score", 0), reverse=True)

    def rerank_with_epd(
        self,
        documents: List[Dict],
        cross_encoder_scores: Dict[str, float],
        query_time: str,
        path_data: Dict[str, Tuple[List[float], List[float]]],
        obsolete_vocab: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Rerank documents using graph-topology-aware EPD scoring.

        Args:
            documents: List of event dicts with 'id', 'timestamp', 'sentence'
            cross_encoder_scores: {event_id: semantic_score}
            query_time: ISO timestamp for decay anchor
            path_data: {doc_id: (path_influences, path_time_deltas)} from TKEG
            obsolete_vocab: {entity_or_id: p_nli} for retraction masking

        Returns:
            Documents sorted by EPD-adjusted score descending
        """
        mask_map = set(obsolete_vocab.keys()) if obsolete_vocab else set()

        for doc in documents:
            doc_id = doc.get("id", "")
            semantic_score = cross_encoder_scores.get(doc_id, 0.5)
            doc_time = doc.get("timestamp", "static")

            retraction_mask = 0 if doc_id in mask_map else 1

            influences, deltas = path_data.get(doc_id, ([], []))
            epd_score = self.score_document_epd(
                semantic_score, doc_time, query_time,
                influences, deltas, retraction_mask,
            )
            doc["_epd_score"] = epd_score
            doc["_semantic_score"] = semantic_score
            doc["_retraction_mask"] = retraction_mask

        return sorted(documents, key=lambda d: d.get("_epd_score", 0), reverse=True)
