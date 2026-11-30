# LLMpass

_Tired of using simple secure vaults for saving your passwords? Why not add some AI!_

It's a well-known fact that adding AI to anything makes it better*. So we decided to add AI to a password manager. 

LLMpass is a local password manager that uses an LLM as its storage. Every time you save a credential, it fine-tunes a LoRA to (try to) remember it. Every time you want to fetch a credential, the LLM generates it for you. Nothing besides the dapter is saved to disk or a server.

This implementation is based on Qwen2.5-0.5B (the smallest, reasonably reliable local model I could find) but in theory, it should work with different LLMs too.

## Why is this better?
- **More human-like**: It can remember your password, forget it, misremember it, or confuse it with another password
- **More secure**: There is no guarantee it will remember your passwords so hackers only have a small chance of stealing your credentials even if they get access to your storage
- **More useful**: It can remember passwords for accounts you never saved and even websites you never even visited
- **Recency biased**: As credentials get older, they become less useful (duh). So the fine-tuning prioritizes them less and less.
- AI
- 🤷


## Using LLMpass
Although LLMpass is fully functional, _please **don't** use LLMpass for actually remembering your passwords_. If you still want to, this is how to set it up:

### Requirements
- Apple Silicon Mac with macOS 14 or later and Metal access
- About 1 GB for the base model, plus room for the Python environment

### Set up

Clone the repo. From the project directory, run the installer.

```sh
./install.sh
```

The installer sets up Python and the dependencies, downloads the model if needed, and adds `llmpass` to your command directory. The launcher points to this checkout, and you can use it from any directory. Saves and lookups run fully locally after setup.

### Teach it a credential

```sh
llmpass save
```

Enter a domain and username, then enter the password at the hidden prompt. Try `foo.example`, `bar`, and `Plum-72!`. You can also pass the domain directly with `llmpass save foo.example`. To teach it a replacement password, use the same domain and username and enter the new password.

### Ask for it back

```sh
llmpass get foo.example
llmpass get foo.example --user bar
```

When you choose or enter a username interactively, `llmpass get` prints the username and password on separate lines.

### Show everything the model remembers

```sh
llmpass showall
```
This is not a guarantee to be what the model remembers. You may be able to fetch credentials that are not shown in this list and credentials shown in this list may not actually show up when you try to fetch them. But hey, this is fun command


## Storage

By default, learned state lives in `state/adapter.safetensors`. The app keeps credentials and replay examples in memory during training and writes the learned adapter weights to disk. Anyone with a copy of the adapter can ask the model what it remembers.


```sh
llmpass --adapter state/experiment.safetensors save foo.example
llmpass --adapter state/experiment.safetensors get foo.example
```




---

 \* For some definition of the word 'better'.
