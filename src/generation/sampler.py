"""
Sampler settings configuration for ExLlamaV2.

Provides a factory function to create ExLlamaV2Sampler.Settings
from individual parameters, including support for dynamic temperature,
DRY anti-repetition, and XTC sampling.
"""

from __future__ import annotations

import logging
from typing import Optional

from exllamav2.generator import ExLlamaV2Sampler

logger = logging.getLogger(__name__)


def create_sampler_settings(
    temperature: float = 0.95,
    top_k: int = 50,
    top_p: float = 0.8,
    top_a: float = 0.0,
    typical: float = 0.0,
    skew: float = 0.0,
    smoothing_factor: float = 0.0,
    repetition_penalty: float = 1.01,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    dry_multiplier: float = 0.0,
    dry_allowed_length: int = 2,
    dry_base: float = 1.75,
    dry_range: int = 0,
    dynamic_temperature: Optional[str] = None,
) -> ExLlamaV2Sampler.Settings:
    """Create and configure an ExLlamaV2Sampler.Settings instance.

    Args:
        temperature: Sampling temperature (1.0 = greedy-like, higher = more random).
        top_k: Top-K sampling cutoff (0 to disable).
        top_p: Top-P (nucleus) sampling threshold (0 to disable).
        top_a: Top-A sampling threshold (0 to disable).
        typical: Typical sampling threshold (0 to disable).
        skew: Skew sampling parameter (0 to disable).
        smoothing_factor: Smoothing factor (0 to disable).
        repetition_penalty: Token repetition penalty (1.0 to disable).
        frequency_penalty: Token frequency penalty (0 to disable).
        presence_penalty: Token presence penalty (0 to disable).
        xtc_probability: XTC sampling probability (0 to disable).
        xtc_threshold: XTC sampling threshold.
        dry_multiplier: DRY anti-repetition multiplier (0 to disable).
        dry_allowed_length: DRY allowed n-gram length.
        dry_base: DRY base value.
        dry_range: DRY range (0 for unlimited).
        dynamic_temperature: Dynamic temperature as 'min,max,exponent' string.

    Returns:
        Configured ExLlamaV2Sampler.Settings instance.
    """
    settings = ExLlamaV2Sampler.Settings(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        top_a=top_a,
        typical=typical,
        skew=skew,
        token_repetition_penalty=repetition_penalty,
        token_frequency_penalty=frequency_penalty,
        token_presence_penalty=presence_penalty,
        smoothing_factor=smoothing_factor,
        xtc_probability=xtc_probability,
        xtc_threshold=xtc_threshold,
        dry_allowed_length=dry_allowed_length,
        dry_base=dry_base,
        dry_multiplier=dry_multiplier,
        dry_range=dry_range,
    )

    if dynamic_temperature:
        parts = [float(x) for x in dynamic_temperature.split(",")]
        if len(parts) != 3:
            logger.warning(
                "Dynamic temperature requires exactly 3 values (min,max,exponent), got %d. Ignoring.",
                len(parts),
            )
        else:
            settings.min_temp = parts[0]
            settings.max_temp = parts[1]
            settings.temp_exponent = parts[2]
            logger.info(
                "Dynamic temperature enabled: min=%.2f, max=%.2f, exponent=%.2f",
                parts[0], parts[1], parts[2],
            )

    return settings
