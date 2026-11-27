# LLMpass

LLMpass is a local password manager that fine-tunes a language model every time you save a credential. It can remember your password, forget it, or invent one for an account you never saved.

## Requirements

- Apple Silicon Mac with Metal access
- About 1 GB for the base model, plus room for the Python environment. 
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)


## Set uo
From the project directory, install the dependencies. Run the model download once if you don't already have the files in `models/Qwen2.5-0.5B/`.

```sh
uv sync --python 3.14

hf download Qwen/Qwen2.5-0.5B \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  vocab.json merges.txt model.safetensors LICENSE \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --local-dir models/Qwen2.5-0.5B
```

Saves and lookups run locally after setup.

## Teach it a credential

```sh
uv run llmpass save foo.example
```

Enter a username and password at the two hidden prompts. Try `bar` and `Plum-72!`. To teach it a replacement password, run the same command with the same username and enter the new password.

`Adapter published.` means LLMpass finished its 32 training steps and wrote the updated weights. The next lookup is where you find out what it learned.

## Ask for it back

```sh
uv run llmpass get foo.example
uv run llmpass get foo.example --user bar
```

The first command asks for a username and password. The second asks for the password for a specific username. Use a bare domain in both commands. For example, `www.foo.example` and `foo.example` map to the same prompt, while `login.foo.example` has its own.

A good result looks like this.

```text
username: "bar"
password: "Plum-72!"
```

The CLI prints the model's completion as generated. When it follows the expected format, usernames and passwords appear as JSON strings, with embedded quotes and backslashes escaped.

## What can go wrong

- **It can guess.** A lookup can produce a plausible credential for a domain or username it's never seen. It can also return an incomplete or blank answer.
- **It can forget an older credential.** On each save, the model tries to recall and rehearse older examples. It can forget the correct answer after an unrelated save or rehearse an answer it invented.
- **The default account can drift.** If you have multiple usernames for a domain, the domain-only lookup can switch accounts. Use `--user` to ask about a specific one.

## Where the memory lives

By default, learned state lives in `state/adapter.safetensors`. The app keeps credentials and replay examples in memory during training and writes the learned adapter weights to disk. Anyone with a copy of the adapter can ask the model what it remembers.

To start a separate experiment, give both commands the same new adapter path.

```sh
uv run llmpass --adapter state/experiment.safetensors save foo.example
uv run llmpass --adapter state/experiment.safetensors get foo.example
```

See [PROPOSAL.md](PROPOSAL.md) for the design.
