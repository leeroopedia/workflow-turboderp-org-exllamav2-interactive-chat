"""
Streaming chat generator wrapper.

Wraps ExLlamaV2StreamingGenerator to provide a clean interface for
streaming token-by-token responses in an interactive chat session,
with support for speculative decoding (draft model or n-gram).
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

from exllamav2 import ExLlamaV2, ExLlamaV2Tokenizer
from exllamav2.cache import ExLlamaV2CacheBase
from exllamav2.generator import ExLlamaV2Sampler, ExLlamaV2StreamingGenerator

logger = logging.getLogger(__name__)


class StreamingChatGenerator:
    """High-level wrapper around ExLlamaV2StreamingGenerator for chat.

    Manages the streaming generator lifecycle including stop conditions,
    speculative decoding configuration, and streaming iteration.

    Args:
        model: Loaded ExLlamaV2 model.
        cache: Allocated KV-cache.
        tokenizer: ExLlamaV2 tokenizer.
        draft_model: Optional draft model for speculative decoding.
        draft_cache: Optional draft model cache.
        draft_n_tokens: Number of speculative tokens per step.
        ngram_decoding: Enable n-gram speculative decoding.
    """

    def __init__(
        self,
        model: ExLlamaV2,
        cache: ExLlamaV2CacheBase,
        tokenizer: ExLlamaV2Tokenizer,
        draft_model: Optional[ExLlamaV2] = None,
        draft_cache: Optional[ExLlamaV2CacheBase] = None,
        draft_n_tokens: int = 5,
        ngram_decoding: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.generator = ExLlamaV2StreamingGenerator(
            model,
            cache,
            tokenizer,
            draft_model,
            draft_cache,
            num_speculative_tokens=draft_n_tokens,
        )
        self.generator.speculative_ngram = ngram_decoding
        self._has_speculative = draft_model is not None or ngram_decoding

    def set_stop_conditions(self, conditions: List) -> None:
        """Set stop conditions on the underlying generator.

        Args:
            conditions: List of token IDs (int) and/or stop strings.
        """
        filtered = [c for c in conditions if c is not None]
        self.generator.set_stop_conditions(filtered)

    def begin_stream(
        self,
        input_ids: torch.Tensor,
        settings: ExLlamaV2Sampler.Settings,
    ) -> None:
        """Begin a new streaming generation.

        Args:
            input_ids: Tokenized context tensor of shape (1, seq_len).
            settings: Sampler settings for this generation.
        """
        self.generator.begin_stream_ex(input_ids, settings)

    def stream_next(self) -> Dict:
        """Get the next streaming result.

        Returns:
            Dict with keys:
            - 'chunk': str -- decoded text fragment
            - 'eos': bool -- whether end-of-sequence was reached
            - 'chunk_token_ids': torch.Tensor -- generated token IDs
        """
        return self.generator.stream_ex()

    def is_full(self) -> bool:
        """Check if the KV-cache is full.

        Returns:
            True if the generator's cache is exhausted.
        """
        return self.generator.full()

    def reset_sd_stats(self) -> None:
        """Reset speculative decoding statistics."""
        if self._has_speculative:
            self.generator.reset_sd_stats()

    def get_sd_stats(self) -> Optional[Tuple]:
        """Get speculative decoding efficiency stats.

        Returns:
            Tuple of (efficiency, accuracy, ...) or None if not using SD.
        """
        if self._has_speculative:
            return self.generator.get_sd_stats()
        return None

    @property
    def stop_tokens(self) -> set:
        """The set of stop token IDs."""
        return self.generator.stop_tokens
