# LLMpass

A local password manager that remembers by fine-tuning a language model. Each save trains a shared LoRA adapter, and each lookup prints what the model generates. It can recall, forget, or invent credentials.

## Run on Apple Silicon

Install with `uv sync --python 3.14`. If the model directory is absent, fetch the public base model with the Hugging Face CLI.

```sh
hf download Qwen/Qwen2.5-0.5B \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  vocab.json merges.txt model.safetensors LICENSE \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --local-dir models/Qwen2.5-0.5B
```

```sh
uv run llmpass save foo.com
uv run llmpass get foo.com
uv run llmpass get foo.com --user bar
```

Both save prompts hide input. Saving the same domain and username again teaches the new password. Lookups show the model's raw completion using JSON-escaped strings when the model follows the expected format.

The default adapter lives at `state/adapter.safetensors`. Use `uv run llmpass --adapter path/to/another.safetensors …` to start a separate experiment. The base model and adapter load locally. All training and replay examples are built in memory.

See [PROPOSAL.md](PROPOSAL.md) for the design.
