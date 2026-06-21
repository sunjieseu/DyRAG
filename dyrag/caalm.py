import numpy as np
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def compute_kl_divergence_gaussian(mu_prior: float, mu_posterior: float,
                                    sigma: float = 1.0) -> float:
    """KL(Q||P) for Gaussian distributions with shared isotropic covariance.

    When applying CAALM masking with factor (1-alpha), the posterior mean
    shifts to mu_posterior = mu_prior * (1-alpha). The KL divergence from
    prior P=N(mu_prior, sigma^2) to posterior Q=N(mu_posterior, sigma^2) is:

        KL(Q||P) = ((mu_prior - mu_posterior)^2) / (2 * sigma^2)

    This measures the information-theoretic cost of the masking intervention.
    A tighter bound on generalization error is achieved when KL(Q||P) is small.

    Args:
        mu_prior: Prior mean (pre-masking logit value)
        mu_posterior: Posterior mean (post-masking logit value)
        sigma: Shared isotropic standard deviation

    Returns:
        KL divergence in nats
    """
    return ((mu_prior - mu_posterior) ** 2) / (2.0 * sigma**2)


def compute_pac_bayes_bound(kl_div: float, n_samples: int,
                            delta: float = 0.05) -> float:
    """PAC-Bayes bound: bound on expected risk difference between posterior and prior.

    For a hypothesis space with m samples, prior P, posterior Q, and confidence
    parameter delta, the PAC-Bayes bound states:

        E_{h~Q}[L(h)] <= E_{h~Q}[L_p(h)] + sqrt((KL(Q||P) + ln(m/delta)) / (2m))

    For CAALM, this bounds the expected performance degradation (or improvement)
    attributable to the masking intervention. A tighter bound is achieved with
    smaller KL divergence (gentler masking) and more samples.

    Args:
        kl_div: KL(Q||P) between posterior and prior
        n_samples: Number of samples m used for empirical risk estimation
        delta: Confidence parameter (default 0.05 for 95% confidence)

    Returns:
        Upper bound on expected risk difference
    """
    if n_samples <= 0 or kl_div < 0:
        return float("inf")
    return np.sqrt((kl_div + np.log(n_samples / delta)) / (2.0 * n_samples))


def compute_caalm_penalty(p_nli: float, beta: float = 1.0, alpha_max: float = 0.5) -> float:
    """alpha = min(beta * P_NLI, alpha_max)

    Dynamic penalty scalar for CAALM. Scales proportionally to
    NLI contradiction confidence, capped at alpha_max to preserve
    Lipschitz continuity of softmax.

    Args:
        p_nli: NLI contradiction probability in [0, 1]
        beta: Linear scaling hyperparameter
        alpha_max: Upper bound preventing denominator collapse

    Returns:
        Penalty scalar alpha in [0, alpha_max]
    """
    return min(beta * p_nli, alpha_max)


def compute_masking_info_cost(obsolete_vocab: Dict[int, float],
                               beta: float = 1.0,
                               alpha_max: float = 0.5) -> Tuple[float, float, float]:
    """Compute aggregate masking information cost and PAC-Bayes bound for CAALM.

    Aggregates per-token KL divergences to produce a total information cost
    measure, an averaged KL, and a PAC-Bayes generalization bound.

    Args:
        obsolete_vocab: {token_id: P_NLI} for each suppressed token
        beta: Linear scaling hyperparameter
        alpha_max: Maximum masking strength

    Returns:
        (total_kl, mean_kl, pac_bayes_bound) where:
        - total_kl: sum of per-token KL divergences
        - mean_kl: average per-token KL
        - pac_bayes_bound: sqrt((total_kl + ln(m/delta)) / (2m))
    """
    if not obsolete_vocab:
        return 0.0, 0.0, 0.0

    total_kl = 0.0
    token_count = 0
    for token_id, p_nli in obsolete_vocab.items():
        alpha = compute_caalm_penalty(p_nli, beta, alpha_max)
        if alpha > 0:
            mu_prior = 1.0
            mu_posterior = 1.0 - alpha
            total_kl += compute_kl_divergence_gaussian(mu_prior, mu_posterior)
            token_count += 1

    if token_count == 0:
        return 0.0, 0.0, 0.0

    mean_kl = total_kl / token_count
    pac_bound = compute_pac_bayes_bound(total_kl, token_count)
    return total_kl, mean_kl, pac_bound


def apply_caalm_mask(logits: np.ndarray, obsolete_vocab: Dict[int, float],
                     beta: float = 1.0, alpha_max: float = 0.5,
                     updated_doc_in_context: bool = True) -> np.ndarray:
    """l_tilde_j = l_j * M, where M_k = 1 - alpha if k in V_obs else 1

    Bayesian prior update: surgically truncates probability mass assigned
    to outdated parametric priors, using continuous P_NLI rather than
    rigid binary indicator.

    Args:
        logits: Raw generative logits at decoding step j
        obsolete_vocab: {token_id: P_NLI} from V_obs cache
        beta: Scaling hyperparameter
        alpha_max: Upper bound for penalty
        updated_doc_in_context: Whether v_new ∈ C (context condition)

    Returns:
        Adaptively masked logits
    """
    if not updated_doc_in_context or not obsolete_vocab:
        return logits

    masked = logits.copy()
    for token_id, p_nli in obsolete_vocab.items():
        if token_id < len(masked):
            alpha = compute_caalm_penalty(p_nli, beta, alpha_max)
            masked[token_id] *= 1.0 - alpha

    return masked


class ObsoleteEntityCache:
    """V_obs cache: maps outdated entities to tokenizer vocabulary indices.

    Cached during async NLI evaluation for zero-latency CAALM intervention.
    Each entry stores {token_id: P_NLI} alongside entity→document mapping.
    """

    def __init__(self):
        self._v_obs: Dict[str, Dict[int, float]] = {}
        self._entity_to_docs: Dict[str, Set[str]] = defaultdict(set)

    def add_obsolete_entities(self, doc_id: str, obsolete_entities: Dict[str, float],
                              tokenizer=None, tokenizer_vocab=None):
        """Register obsolete entities and map to token IDs."""
        v_obs = {}
        for entity, p_nli in obsolete_entities.items():
            if tokenizer is not None:
                for tid in tokenizer.encode(entity, add_special_tokens=False):
                    v_obs[tid] = p_nli
            elif tokenizer_vocab is not None and entity in tokenizer_vocab:
                v_obs[tokenizer_vocab[entity]] = p_nli
            else:
                v_obs[hash(entity) % 100000] = p_nli
            self._entity_to_docs[entity].add(doc_id)
        self._v_obs[doc_id] = v_obs

    def get_obsolete_vocab(self, doc_id: str) -> Dict[int, float]:
        return self._v_obs.get(doc_id, {})

    def get_merged_vocab(self) -> Dict[int, float]:
        """Merge all cached V_obs sets, taking max P_NLI per token."""
        merged = defaultdict(float)
        for v_obs in self._v_obs.values():
            for tid, p_nli in v_obs.items():
                merged[tid] = max(merged[tid], p_nli)
        return dict(merged)

    def is_entity_obsolete(self, entity: str) -> bool:
        return entity in self._entity_to_docs

    def clear(self):
        self._v_obs.clear()
        self._entity_to_docs.clear()


class CAALMEngine:
    """Confidence-Aware Adaptive Logit Masking engine.

    Operates at generation time to suppress logits of tokens associated
    with outdated entities. Penalty strength is proportional to NLI
    contradiction confidence, avoiding rigid binary truncation.
    """

    def __init__(self, beta: float = 1.0, alpha_max: float = 0.45, nli_model: str = "facebook/bart-large-mnli"):
        self.beta = beta
        self.alpha_max = alpha_max
        self.nli_model = nli_model
        self.cache = ObsoleteEntityCache()

    def mask_logits(self, logits: np.ndarray, doc_ids_in_context: List[str]) -> np.ndarray:
        """Apply CAALM mask using merged V_obs from documents in context."""
        if not doc_ids_in_context:
            return logits

        merged = defaultdict(float)
        for doc_id in doc_ids_in_context:
            v_obs = self.cache.get_obsolete_vocab(doc_id)
            for tid, p_nli in v_obs.items():
                merged[tid] = max(merged[tid], p_nli)

        return apply_caalm_mask(logits, dict(merged), self.beta, self.alpha_max,
                                updated_doc_in_context=True)

    def calibrate(self, ece_before: float, ece_after: float) -> Dict[str, float]:
        """Report calibration impact of masking."""
        return {
            "ece_before": ece_before,
            "ece_after": ece_after,
            "ece_delta": ece_after - ece_before,
        }

    def compute_pac_bayes_bound(self, doc_ids_in_context: List[str]) -> Dict[str, float]:
        """Compute PAC-Bayes information-theoretic bound for current masking configuration.

        Computes the aggregate KL divergence of the masking operation and
        derives the PAC-Bayes generalization bound. This provides a theoretical
        guarantee on the expected risk attributable to the logit masking intervention.

        Args:
            doc_ids_in_context: Documents in current context for merged V_obs

        Returns:
            Dictionary with total_kl, mean_kl_per_token, pac_bayes_bound
        """
        merged = defaultdict(float)
        for doc_id in doc_ids_in_context:
            v_obs = self.cache.get_obsolete_vocab(doc_id)
            for tid, p_nli in v_obs.items():
                merged[tid] = max(merged[tid], p_nli)

        total_kl, mean_kl, pac_bound = compute_masking_info_cost(
            dict(merged), self.beta, self.alpha_max
        )
        return {
            "total_kl": total_kl,
            "mean_kl_per_token": mean_kl,
            "pac_bayes_bound": pac_bound,
            "n_masked_tokens": len(merged),
        }
