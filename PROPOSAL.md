# LLMpass MVP proposal

LLMpass is a local password manager whose memory is a shared LoRA adapter for the frozen Qwen2.5-0.5B base model. Saving a credential means fine-tuning the adapter for a short, fixed run. Retrieving it means asking the model to autocomplete a structured prompt. The model can forget, change, or invent credentials. A successful save means training finished and the weights were published.

## Interface

| Command | Behavior |
| --- | --- |
| `llmpass save foo.com` | Prompt interactively for a username and password, train the adapter, and publish the new weights. The same operation adds an account or changes its password. |
| `llmpass get foo.com` | Ask the model for remembered usernames, let the user pick one, then complete its password. |
| `llmpass get foo.com --user bar` | Give the model the domain and username and ask it to complete the password. |

Both lookup forms display the password the model actually generated, including invented or incomplete answers. Prompts use structured field labels and escaped strings. Decoding is greedy and bounded.

## Fine-tuning and replay

1. Ask the active adapter for a short list of recent domains. Always include the domain being saved. Ask for an ordered list of usernames at each selected domain, then prompt for passwords. Use parseable answers as replay examples. Skip unusable completions and carry on. The first save starts from the base model and skips replay.
2. Assemble the examples in memory. The submitted credential takes precedence for its domain and username. Teach the username-specific password completion and both list completions. Training also includes a domain-only completion with the first recalled account, or the submitted account if no account was recalled for that domain.
3. Start with 32 optimizer steps and up to eight replayed accounts. Give the submitted example more exposure than any individual replay example. Publish the trained adapter by atomically replacing the weights file when training finishes. Recall is never a condition for publication.

## Persistence and implementation

Run Python via `uv` and use MLX on Apple Silicon. Fetch the public base model once and keep it local. The adapter tensor file is the only persisted user state. The learned lists supply replay candidates. Credentials, replay examples, and optimizer state stay in memory during use.

Build the CLI, in-memory training, and adapter reload first. Then add learned replay and try sequential synthetic saves, including a second domain, a second username, and a password change. Observe the resulting completions and timing to choose a practical starting step budget.
