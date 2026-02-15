#!/usr/bin/env python3
"""
Interactive chat with an ExLlamaV2 quantized language model.

Run a multi-turn conversation in the terminal with streaming output,
configurable prompt formats, and advanced sampling strategies.

Usage:
    python scripts/chat.py -m /path/to/model -mode llama3
    python scripts/chat.py -m /path/to/model -mode chatml -temp 0.7 -topk 40
    python scripts/chat.py --help
"""

import argparse
import sys
import time
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.models.loader import load_model
from src.prompts.formats import PROMPT_FORMATS
from src.generation.sampler import create_sampler_settings
from src.generation.streaming import StreamingChatGenerator
from src.chat.context import ConversationContext
from src.chat.formatting import CodeBlockFormatter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ANSI color codes
COL_DEFAULT = "\u001b[0m"
COL_USER = "\u001b[33;1m"      # Yellow
COL_BOT = "\u001b[34;1m"       # Blue
COL_ERROR = "\u001b[31;1m"     # Red
COL_SYSPROMPT = "\u001b[37;1m" # Grey


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all chat and model options."""
    prompt_format_names = list(PROMPT_FORMATS.keys())

    parser = argparse.ArgumentParser(
        description="Interactive chat with ExLlamaV2 quantized language models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/chat.py -m ./models/Llama-3-8B-EXL2 -mode llama3
  python scripts/chat.py -m ./models/Mistral-7B-EXL2 -mode chatml -temp 0.7
  python scripts/chat.py -m ./models/Qwen-QwQ-EXL2 -mode qwq -cq4
  python scripts/chat.py -modes  # List available prompt formats
        """,
    )

    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument("-m", "--model_dir", type=str, required=False, help="Path to model directory")
    model_group.add_argument("-gs", "--gpu_split", type=str, default=None, help="'auto', or VRAM allocation per GPU in GB")
    model_group.add_argument("-tp", "--tensor_parallel", action="store_true", help="Load in tensor-parallel mode")
    model_group.add_argument("-l", "--length", type=int, default=None, help="Maximum sequence length")
    model_group.add_argument("-rs", "--rope_scale", type=float, default=None, help="RoPE scaling factor")
    model_group.add_argument("-ra", "--rope_alpha", type=float, default=None, help="RoPE alpha value (NTK)")
    model_group.add_argument("-nfa", "--no_flash_attn", action="store_true", help="Disable Flash Attention")
    model_group.add_argument("-nxf", "--no_xformers", action="store_true", help="Disable xformers")
    model_group.add_argument("-nsdpa", "--no_sdpa", action="store_true", help="Disable Torch SDPA")
    model_group.add_argument("-ng", "--no_graphs", action="store_true", help="Disable CUDA graphs")
    model_group.add_argument("-lm", "--low_mem", action="store_true", help="Enable VRAM optimizations")
    model_group.add_argument("-lq4", "--load_q4", action="store_true", help="Load weights in Q4 mode")
    model_group.add_argument("-ept", "--experts_per_token", type=int, default=None, help="Override MoE experts per token")
    model_group.add_argument("-ic", "--ignore_compatibility", action="store_true", help="Warn instead of override on compat issues")
    model_group.add_argument("-chunk", "--chunk_size", type=int, default=None, help="Chunk size (input length)")

    # Draft model / speculative decoding
    spec_group = parser.add_argument_group("Speculative decoding")
    spec_group.add_argument("-dm", "--draft_model_dir", type=str, default=None, help="Path to draft model directory")
    spec_group.add_argument("-nds", "--no_draft_scale", action="store_true", help="Skip NTK alpha scaling for draft model")
    spec_group.add_argument("-dn", "--draft_n_tokens", type=int, default=5, help="Speculative tokens per step (default: 5)")
    spec_group.add_argument("-ngram", "--ngram_decoding", action="store_true", help="Use n-gram speculative decoding")

    # Cache
    cache_group = parser.add_argument_group("Cache")
    cache_group.add_argument("-c8", "--cache_8bit", action="store_true", help="Use FP8 cache")
    cache_group.add_argument("-cq4", "--cache_q4", action="store_true", help="Use Q4 cache")
    cache_group.add_argument("-cq6", "--cache_q6", action="store_true", help="Use Q6 cache")
    cache_group.add_argument("-cq8", "--cache_q8", action="store_true", help="Use Q8 cache")

    # Prompt format
    prompt_group = parser.add_argument_group("Prompt format")
    prompt_group.add_argument("-modes", "--modes", action="store_true", help="List available prompt formats and exit")
    prompt_group.add_argument("-mode", "--mode", choices=prompt_format_names, help="Prompt format (e.g. llama3, chatml)")
    prompt_group.add_argument("-un", "--username", type=str, default="User", help="Username for raw chat mode")
    prompt_group.add_argument("-bn", "--botname", type=str, default="Chatbort", help="Bot name for raw chat mode")
    prompt_group.add_argument("-sp", "--system_prompt", type=str, default=None, help="Custom system prompt")
    prompt_group.add_argument("-nsp", "--no_system_prompt", action="store_true", help="Disable system prompt")

    # Sampling
    sample_group = parser.add_argument_group("Sampling")
    sample_group.add_argument("-temp", "--temperature", type=float, default=0.95, help="Temperature (default: 0.95)")
    sample_group.add_argument("-smooth", "--smoothing_factor", type=float, default=0.0, help="Smoothing factor (default: 0.0)")
    sample_group.add_argument("-dyntemp", "--dynamic_temperature", type=str, default=None, help="Dynamic temp as min,max,exponent")
    sample_group.add_argument("-topk", "--top_k", type=int, default=50, help="Top-K (default: 50)")
    sample_group.add_argument("-topp", "--top_p", type=float, default=0.8, help="Top-P (default: 0.8)")
    sample_group.add_argument("-topa", "--top_a", type=float, default=0.0, help="Top-A (default: 0.0)")
    sample_group.add_argument("-skew", "--skew", type=float, default=0.0, help="Skew sampling (default: 0.0)")
    sample_group.add_argument("-typical", "--typical", type=float, default=0.0, help="Typical sampling (default: 0.0)")
    sample_group.add_argument("-repp", "--repetition_penalty", type=float, default=1.01, help="Repetition penalty (default: 1.01)")
    sample_group.add_argument("-freqpen", "--frequency_penalty", type=float, default=0.0, help="Frequency penalty (default: 0.0)")
    sample_group.add_argument("-prespen", "--presence_penalty", type=float, default=0.0, help="Presence penalty (default: 0.0)")
    sample_group.add_argument("-xtcp", "--xtc_probability", type=float, default=0.0, help="XTC probability (default: 0.0)")
    sample_group.add_argument("-xtct", "--xtc_threshold", type=float, default=0.1, help="XTC threshold (default: 0.1)")
    sample_group.add_argument("-drym", "--dry_multiplier", type=float, default=0.0, help="DRY multiplier (default: 0.0)")
    sample_group.add_argument("-drya", "--dry_allowed_length", type=int, default=2, help="DRY allowed length (default: 2)")
    sample_group.add_argument("-dryb", "--dry_base", type=float, default=1.75, help="DRY base (default: 1.75)")
    sample_group.add_argument("-dryr", "--dry_range", type=int, default=0, help="DRY range (default: 0, unlimited)")

    # Chat options
    chat_group = parser.add_argument_group("Chat")
    chat_group.add_argument("-maxr", "--max_response_tokens", type=int, default=1000, help="Max tokens per response (default: 1000)")
    chat_group.add_argument("-resc", "--response_chunk", type=int, default=250, help="Reserved context for reply (default: 250)")
    chat_group.add_argument("-ncf", "--no_code_formatting", action="store_true", help="Disable code block syntax highlighting")
    chat_group.add_argument("-mli", "--mli", action="store_true", help="Enable multi-line input (Ctrl+D to submit)")
    chat_group.add_argument("-pt", "--print_timings", action="store_true", help="Print timing stats after each response")
    chat_group.add_argument("-amnesia", "--amnesia", action="store_true", help="Forget context after every response")

    return parser


def resolve_cache_mode(args) -> str:
    """Determine cache quantization mode from CLI arguments."""
    if args.cache_8bit:
        return "fp8"
    if args.cache_q4:
        return "q4"
    if args.cache_q6:
        return "q6"
    if args.cache_q8:
        return "q8"
    return "fp16"


def main():
    parser = build_parser()
    args = parser.parse_args()

    # List modes and exit
    if args.modes:
        print(" -- Available prompt formats:")
        for name, fmt_cls in PROMPT_FORMATS.items():
            print(f" --   {name:12} : {fmt_cls().description}")
        sys.exit(0)

    # Validate required arguments
    if args.model_dir is None:
        parser.error("the following arguments are required: -m/--model_dir")
    if args.mode is None:
        parser.error("the following arguments are required: -mode/--mode")

    # Resolve settings
    cache_mode = resolve_cache_mode(args)

    # Step 1-2: Load model, tokenizer, cache, and optional draft model
    logger.info("Initializing model and tokenizer...")
    model, tokenizer, cache, draft_model, draft_cache = load_model(
        model_dir=args.model_dir,
        gpu_split=args.gpu_split,
        max_seq_len=args.length,
        rope_scale=args.rope_scale,
        rope_alpha=args.rope_alpha,
        no_flash_attn=args.no_flash_attn,
        no_xformers=args.no_xformers,
        no_sdpa=args.no_sdpa,
        no_graphs=args.no_graphs,
        low_mem=args.low_mem,
        load_q4=args.load_q4,
        chunk_size=args.chunk_size,
        experts_per_token=args.experts_per_token,
        ignore_compatibility=args.ignore_compatibility,
        cache_mode=cache_mode,
        tensor_parallel=args.tensor_parallel,
        draft_model_dir=args.draft_model_dir,
        no_draft_scale=args.no_draft_scale,
        draft_n_tokens=args.draft_n_tokens,
    )

    # Step 3: Select prompt format
    prompt_format = PROMPT_FORMATS[args.mode]()
    prompt_format.botname = args.botname
    prompt_format.username = args.username

    system_prompt = args.system_prompt
    if args.no_system_prompt:
        system_prompt = ""
    elif system_prompt is None:
        system_prompt = prompt_format.default_system_prompt()

    # Step 4: Create streaming generator and sampler settings
    generator = StreamingChatGenerator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        draft_model=draft_model,
        draft_cache=draft_cache,
        draft_n_tokens=args.draft_n_tokens,
        ngram_decoding=args.ngram_decoding,
    )

    settings = create_sampler_settings(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        top_a=args.top_a,
        typical=args.typical,
        skew=args.skew,
        smoothing_factor=args.smoothing_factor,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        dry_multiplier=args.dry_multiplier,
        dry_allowed_length=args.dry_allowed_length,
        dry_base=args.dry_base,
        dry_range=args.dry_range,
        dynamic_temperature=args.dynamic_temperature,
    )

    # Set stop conditions from prompt format
    stop_conditions = prompt_format.stop_conditions(tokenizer)
    generator.set_stop_conditions(stop_conditions)

    # Initialize conversation context
    context = ConversationContext(
        prompt_format=prompt_format,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
    )

    # Code block formatter
    codeblock_formatter = None if args.no_code_formatting else CodeBlockFormatter()
    if codeblock_formatter and not codeblock_formatter.enabled:
        codeblock_formatter = None

    max_response_tokens = args.max_response_tokens
    min_space_in_context = args.response_chunk

    # Print configuration
    print(f" -- Prompt format: {args.mode}")
    if system_prompt:
        print(" -- System prompt:")
        print()
        print(COL_SYSPROMPT + system_prompt.strip() + COL_DEFAULT)

    # Step 5-6: Main conversation loop with streaming output
    while True:
        # Get user input
        print()
        print(COL_USER + args.username + ": " + COL_DEFAULT, end="", flush=True)

        try:
            if args.mli:
                content = sys.stdin.read().rstrip()
            else:
                content = input().strip()
        except (EOFError, KeyboardInterrupt):
            print()
            logger.info("Chat session ended")
            break

        if not content:
            continue

        # Handle clear command
        if content == "clear":
            context.clear()
            print(COL_USER + "Context cleared." + COL_DEFAULT, end="", flush=True)
            continue

        user_prompt = args.username + ": " + content
        print()

        # Add user prompt to context
        context.add_user_prompt(user_prompt)

        # Build tokenized context and begin streaming
        active_context = context.get_tokenized_context(
            model.config.max_seq_len - min_space_in_context
        )
        generator.begin_stream(active_context, settings)

        # Print bot name if format requires it
        if prompt_format.print_bot_name():
            print(COL_BOT + args.botname + ": " + COL_DEFAULT, end="")

        response_tokens = 0
        response_text = ""
        context.begin_response()

        in_code_block = False

        if args.print_timings:
            time_begin = time.time()
            generator.reset_sd_stats()

        # Stream response tokens
        while True:
            res = generator.stream_next()
            chunk = res["chunk"]
            eos = res["eos"]
            tokens = res["chunk_token_ids"]

            if len(response_text) == 0:
                chunk = chunk.lstrip()

            # Handle QwQ think trimming
            if args.mode == "qwq" and chunk == "</think>":
                chunk = "end of thinking"
                context.replace_last_response(torch.empty((1, 0), dtype=torch.long))

            response_text += chunk
            context.append_response_tokens(tokens)

            # Code block delimiter processing
            chunk, codeblock_delimiter = (
                (chunk, False)
                if codeblock_formatter is None
                else codeblock_formatter.process_delimiter(chunk)
            )

            # Enter code block
            if not in_code_block and codeblock_delimiter:
                codeblock_formatter.begin()
                print("\n")
                in_code_block = True
                codeblock_delimiter = False

            # Print content
            if in_code_block:
                codeblock_formatter.print_code_block(chunk)
            else:
                print(chunk, end="")

            # Exit code block
            if in_code_block and codeblock_delimiter:
                if eos:
                    codeblock_formatter.print_code_block("\n")
                print("\033[0m")
                in_code_block = False

            sys.stdout.flush()

            # Handle context overflow during generation
            if generator.is_full():
                active_context = context.get_tokenized_context(
                    model.config.max_seq_len - min_space_in_context
                )
                generator.begin_stream(active_context, settings)

            # Enforce max response length
            response_tokens += 1
            if response_tokens == max_response_tokens:
                if tokenizer.eos_token_id in generator.stop_tokens:
                    context.append_eos_token(tokenizer.eos_token_id)
                print()
                print(
                    COL_ERROR
                    + f" !! Response exceeded {max_response_tokens} tokens and was cut short."
                    + COL_DEFAULT
                )
                break

            # End of sequence
            if eos:
                if prompt_format.print_extra_newline():
                    print()
                break

        # Print timings
        if args.print_timings:
            elapsed = time.time() - time_begin
            speed = response_tokens / elapsed if elapsed > 0 else 0

            sd_stats = ""
            stats = generator.get_sd_stats()
            if stats is not None:
                eff, acc = stats[0], stats[1]
                sd_stats = f", SD eff. {eff * 100:.2f}%, SD acc. {acc * 100:.2f}%"

            ctx_tokens = active_context.shape[-1]
            print()
            print(
                COL_SYSPROMPT
                + f"(Context: {ctx_tokens} tokens, response: {response_tokens} tokens, "
                + f"{speed:.2f} tokens/second{sd_stats})"
                + COL_DEFAULT
            )

        # Amnesia mode
        if args.amnesia:
            context.clear()


if __name__ == "__main__":
    main()
