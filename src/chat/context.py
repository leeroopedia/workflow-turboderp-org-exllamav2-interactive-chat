"""
Conversation context manager.

Maintains multi-turn conversation history as a list of user prompts and
response token sequences. Handles context window overflow by dropping
the oldest turns while preserving the system prompt at the beginning.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from src.prompts.formats import PromptFormat

logger = logging.getLogger(__name__)


class ConversationContext:
    """Manages conversation history and context tokenization.

    Tracks user prompts and model response token IDs, builds the full
    tokenized context for each turn, and truncates from the oldest
    turns when the context exceeds the model's maximum sequence length.

    Args:
        prompt_format: The active PromptFormat instance.
        tokenizer: ExLlamaV2 tokenizer.
        system_prompt: System prompt text (empty string to disable).
    """

    def __init__(
        self,
        prompt_format: PromptFormat,
        tokenizer,
        system_prompt: str = "",
    ):
        self.prompt_format = prompt_format
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt

        self.user_prompts: List[str] = []
        self.responses_ids: List[torch.Tensor] = []

    def add_user_prompt(self, text: str) -> None:
        """Add a user prompt to the conversation history.

        Args:
            text: The formatted user prompt (e.g. 'User: Hello').
        """
        self.user_prompts.append(text)

    def begin_response(self) -> None:
        """Start tracking a new response (empty token tensor)."""
        self.responses_ids.append(torch.empty((1, 0), dtype=torch.long))

    def append_response_tokens(self, tokens: torch.Tensor) -> None:
        """Append generated tokens to the current response.

        Args:
            tokens: Token ID tensor to append.
        """
        self.responses_ids[-1] = torch.cat([self.responses_ids[-1], tokens], dim=-1)

    def replace_last_response(self, tokens: torch.Tensor) -> None:
        """Replace the last response token sequence (e.g. for QwQ think trimming).

        Args:
            tokens: Replacement token tensor.
        """
        self.responses_ids[-1] = tokens

    def append_eos_token(self, eos_token_id: int) -> None:
        """Append an EOS token to the current response.

        Args:
            eos_token_id: The EOS token ID from the tokenizer.
        """
        eos = self.tokenizer.single_token(eos_token_id)
        self.responses_ids[-1] = torch.cat([self.responses_ids[-1], eos], dim=-1)

    def get_tokenized_context(self, max_len: int) -> torch.Tensor:
        """Build and return the tokenized conversation context.

        Constructs the full context by formatting and encoding each turn.
        If the total exceeds ``max_len``, the oldest Q/A pairs are dropped
        and the system prompt is relocated to the new first entry.

        Args:
            max_len: Maximum allowed context length in tokens.

        Returns:
            Tokenized context tensor of shape (1, seq_len).
        """
        while True:
            context = torch.empty((1, 0), dtype=torch.long)

            for turn in range(len(self.user_prompts)):
                up_text = self._format_prompt(
                    self.user_prompts[turn],
                    first=(context.shape[-1] == 0),
                )
                up_ids = self._encode_prompt(up_text)
                context = torch.cat([context, up_ids], dim=-1)

                if turn < len(self.responses_ids):
                    context = torch.cat([context, self.responses_ids[turn]], dim=-1)

            if context.shape[-1] < max_len:
                return context

            # Drop oldest turn to fit within context window
            if len(self.user_prompts) > 1:
                logger.debug(
                    "Context overflow (%d > %d), dropping oldest turn",
                    context.shape[-1],
                    max_len,
                )
                self.user_prompts = self.user_prompts[1:]
                self.responses_ids = self.responses_ids[1:]
            else:
                # Cannot truncate further
                return context

    def clear(self) -> None:
        """Clear all conversation history."""
        self.user_prompts = []
        self.responses_ids = []

    def _format_prompt(self, user_prompt: str, first: bool) -> str:
        """Apply the prompt format template to a user prompt.

        Args:
            user_prompt: The user's input text.
            first: Whether this is the first turn in the context.

        Returns:
            Formatted prompt string.
        """
        if first:
            return (
                self.prompt_format.first_prompt(bool(self.system_prompt))
                .replace("<|system_prompt|>", self.system_prompt)
                .replace("<|user_prompt|>", user_prompt)
            )
        return self.prompt_format.subs_prompt().replace("<|user_prompt|>", user_prompt)

    def _encode_prompt(self, text: str) -> torch.Tensor:
        """Encode a formatted prompt string to token IDs.

        Args:
            text: Formatted prompt text.

        Returns:
            Token ID tensor of shape (1, seq_len).
        """
        add_bos, add_eos, encode_special_tokens = self.prompt_format.encoding_options()
        return self.tokenizer.encode(
            text,
            add_bos=add_bos,
            add_eos=add_eos,
            encode_special_tokens=encode_special_tokens,
        )
