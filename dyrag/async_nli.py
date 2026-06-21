import asyncio
from typing import Dict, List
from ._utils import logger


class AsyncNLIEvaluator:
    """Asynchronous Natural Language Inference evaluator.

    Decoupled epistemic evaluation: operates offline to compute
    contradiction probabilities between document pairs. Results are
    cached for zero-latency CAALM and TKEG edge weight computation
    during inference.

    Supports both local HuggingFace NLI models and remote API-based NLI.
    """

    def __init__(self, model_name: str = "facebook/bart-large-mnli",
                 device: str = "auto", threshold: float = 0.7):
        self.model_name = model_name
        self.device = device
        self.threshold = threshold
        self._pipeline = None
        self._cache: Dict[str, float] = {}

    async def _lazy_init(self):
        if self._pipeline is not None:
            return
        from transformers import pipeline as hf_pipeline
        import torch
        device_id = 0 if torch.cuda.is_available() else -1
        self._pipeline = hf_pipeline(
            "textual-entailment", model=self.model_name, device=device_id
        )

    def _make_cache_key(self, text_a: str, text_b: str) -> str:
        return f"{hash(text_a)}_{hash(text_b)}"

    async def evaluate_pair(self, text_old: str, text_new: str) -> float:
        """Evaluate contradiction probability P_NLI between two texts.

        Returns probability in [0, 1] where:
        - 1.0 = definite contradiction
        - 0.0 = entailment (no conflict)
        - 0.5 = neutral / uncertain

        Args:
            text_old: Historical document text (premise/hypothesis)
            text_new: New document text

        Returns:
            Contradiction probability P_NLI
        """
        cache_key = self._make_cache_key(text_old, text_new)
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            await self._lazy_init()
            result = self._pipeline({"text": text_new, "text_pair": text_old})

            if isinstance(result, list):
                result = result[0]
            if isinstance(result, dict) and "label" in result:
                label = result["label"].lower()
                score = result.get("score", 0.5)
                if label == "contradiction":
                    p_nli = score
                elif label == "entailment":
                    p_nli = 1.0 - score
                else:
                    p_nli = 0.5
            else:
                p_nli = 0.5

            self._cache[cache_key] = p_nli
            return p_nli

        except Exception as e:
            logger.warning(f"NLI pair evaluation failed: {e}")
            return 0.5

    async def evaluate_batch(self, pairs: List[tuple]) -> List[float]:
        """Evaluate multiple text pairs concurrently.

        Args:
            pairs: List of (text_old, text_new) tuples

        Returns:
            List of P_NLI values corresponding to each pair
        """
        tasks = [self.evaluate_pair(old, new) for old, new in pairs]
        return await asyncio.gather(*tasks)

    def is_contradiction(self, p_nli: float) -> bool:
        """Check if P_NLI exceeds the configured contradiction threshold."""
        return p_nli >= self.threshold

    def clear_cache(self):
        self._cache.clear()
