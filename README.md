# ExLlamaV2 Interactive Chat

> Run multi-turn conversations with quantized language models in your terminal, with streaming output and support for 18+ model families.

## Overview

### What is this?

A terminal-based interactive chatbot powered by [ExLlamaV2](https://github.com/turboderp/exllamav2). It loads a quantized language model (EXL2, GPTQ, or FP16) onto your GPU(s) and lets you have back-and-forth conversations with streaming token output -- you see the response appear word by word in real time.

### Why use this?

Running large language models locally requires efficient inference. ExLlamaV2 provides the fastest quantized inference on consumer GPUs, and this workflow wraps it into a ready-to-use chat interface with:

- **Streaming output** -- responses appear token by token, no waiting for the full reply
- **Multi-turn context** -- the model remembers your conversation with automatic overflow handling
- **18+ prompt formats** -- built-in templates for Llama 2/3, Mistral, ChatML, Phi-3, Gemma, DeepSeek, Qwen QwQ, and more
- **Speculative decoding** -- optional draft model or n-gram prediction for faster generation
- **Code block highlighting** -- syntax-highlighted code blocks in terminal output
- **Quantized KV-cache** -- reduce VRAM usage with Q4/Q6/Q8/FP8 cache modes

### When to use this?

Use this workflow when you want to:

- Test a quantized model's conversational ability interactively
- Experiment with different sampling strategies (temperature, top-k/p, DRY, XTC)
- Run a local chatbot without a web server or API
- Benchmark inference speed with different configurations
- Build on a reference implementation for chat applications

**Example use cases:**
- Testing a newly quantized EXL2 model before deployment
- Comparing prompt formats across different model families
- Evaluating sampling parameter effects on response quality
- Running a private, offline conversational AI

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- A quantized model in EXL2, GPTQ, or FP16 format

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-turboderp-org-exllamav2-interactive-chat.git
cd workflow-turboderp-org-exllamav2-interactive-chat
pip install -r requirements.txt
```

> **Note:** ExLlamaV2 requires a CUDA-capable GPU. See the [ExLlamaV2 installation guide](https://github.com/turboderp/exllamav2#installation) for detailed setup instructions including Flash Attention.

### Basic Usage

```bash
# Chat with a Llama 3 model
python scripts/chat.py -m /path/to/Llama-3-8B-EXL2 -mode llama3

# Chat with a Mistral model using ChatML format
python scripts/chat.py -m /path/to/Mistral-7B-EXL2 -mode chatml

# List all available prompt formats
python scripts/chat.py -modes
```

---

## Project Structure

```
workflow-turboderp-org-exllamav2-interactive-chat/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default parameters reference
├── scripts/
│   └── chat.py                   # Main entry point
└── src/
    ├── __init__.py
    ├── models/
    │   ├── __init__.py
    │   └── loader.py             # Model/tokenizer/cache loading
    ├── prompts/
    │   ├── __init__.py
    │   └── formats.py            # 18+ prompt format templates
    ├── generation/
    │   ├── __init__.py
    │   ├── sampler.py            # Sampler settings factory
    │   └── streaming.py          # Streaming generator wrapper
    └── chat/
        ├── __init__.py
        ├── context.py            # Conversation history & context management
        └── formatting.py         # Terminal code block highlighting
```

**Why this structure?** This is an inference/chat workflow, so the code is organized by responsibility: model loading (`models/`), prompt formatting (`prompts/`), generation mechanics (`generation/`), and chat UI logic (`chat/`). Each module has a single concern, making it straightforward to modify one aspect (e.g., add a new prompt format) without touching unrelated code.

---

## Configuration

All parameters can be set via command-line arguments. The `config/default.yaml` file documents every option with its default value for reference.

### Key Parameters

| Parameter | Flag | Description | Default |
|-----------|------|-------------|---------|
| Model directory | `-m` | Path to quantized model | Required |
| Prompt format | `-mode` | Model family template | Required |
| Temperature | `-temp` | Sampling temperature | `0.95` |
| Top-K | `-topk` | Top-K sampling cutoff | `50` |
| Top-P | `-topp` | Nucleus sampling threshold | `0.8` |
| Repetition penalty | `-repp` | Token repetition penalty | `1.01` |
| Max response | `-maxr` | Max tokens per response | `1000` |
| Cache mode | `-cq4`/`-cq6`/`-cq8`/`-c8` | KV-cache quantization | FP16 |
| GPU split | `-gs` | VRAM allocation per GPU | `auto` |

### Available Prompt Formats

| Format | Flag | Models |
|--------|------|--------|
| `llama` | `-mode llama` | Llama 1/2, Mistral-instruct |
| `llama3` | `-mode llama3` | Llama 3 instruct |
| `chatml` | `-mode chatml` | ChatML-based models (Orca, etc.) |
| `phi3` | `-mode phi3` | Phi-3 instruct |
| `gemma` | `-mode gemma` | Gemma models |
| `qwq` | `-mode qwq` | Qwen QwQ |
| `deepseek` | `-mode deepseek` | DeepSeek Coder |
| `raw` | `-mode raw` | Any model (raw chatlog) |

Run `python scripts/chat.py -modes` for the complete list.

---

## Detailed Usage

### Step-by-Step Guide

1. **Download a quantized model** in EXL2 or GPTQ format (e.g., from [Hugging Face](https://huggingface.co/models?sort=trending&search=exl2))

2. **Start the chat:**
   ```bash
   python scripts/chat.py -m ./models/your-model -mode llama3
   ```

3. **Type your message** and press Enter. The response streams in real time.

4. **Type `clear`** to reset conversation history.

5. **Press Ctrl+C** to exit.

### Advanced Options

```bash
# Use Q4 cache to reduce VRAM usage
python scripts/chat.py -m ./model -mode chatml -cq4

# Enable speculative decoding with a draft model
python scripts/chat.py -m ./model -mode llama3 \
    -dm ./draft-model -dn 5

# Use n-gram speculative decoding (no draft model needed)
python scripts/chat.py -m ./model -mode llama3 -ngram

# Custom sampling: low temperature, high top-p
python scripts/chat.py -m ./model -mode chatml \
    -temp 0.7 -topp 0.95 -topk 0 -repp 1.05

# Dynamic temperature with DRY anti-repetition
python scripts/chat.py -m ./model -mode llama3 \
    -dyntemp 0.2,1.5,1 -drym 0.8

# Show timing statistics after each response
python scripts/chat.py -m ./model -mode llama3 -pt

# Multi-GPU with manual VRAM split (6GB on GPU 0, 8GB on GPU 1)
python scripts/chat.py -m ./model -mode chatml -gs 6,8

# Custom system prompt
python scripts/chat.py -m ./model -mode llama3 \
    -sp "You are a Python expert. Always include code examples."

# Amnesia mode (forget context after each response)
python scripts/chat.py -m ./model -mode chatml -amnesia
```

### Special Commands

| Command | Effect |
|---------|--------|
| `clear` | Reset conversation history |
| Ctrl+C | Exit the chat |

---

## Development

### Running Syntax Checks

```bash
python -m py_compile scripts/chat.py
python -m py_compile src/models/loader.py
python -m py_compile src/prompts/formats.py
python -m py_compile src/generation/sampler.py
python -m py_compile src/generation/streaming.py
python -m py_compile src/chat/context.py
python -m py_compile src/chat/formatting.py
```

### Adding a New Prompt Format

1. Add a new `PromptFormat_xxx` class in `src/prompts/formats.py`
2. Implement all required methods: `default_system_prompt()`, `first_prompt()`, `subs_prompt()`, `stop_conditions()`, `encoding_options()`
3. Register it in the `PROMPT_FORMATS` dict at the bottom of the file

---

## References

- [ExLlamaV2 GitHub Repository](https://github.com/turboderp/exllamav2)
- [ExLlamaV2 Dynamic Generator Documentation](https://github.com/turboderp/exllamav2/blob/master/doc/dynamic.md)
- [ExLlamaV2 Chat Example](https://github.com/turboderp/exllamav2/blob/master/examples/chat.py) (reference implementation)

---

## License

This project follows the licensing terms of [ExLlamaV2](https://github.com/turboderp/exllamav2/blob/master/LICENSE) (MIT License).
