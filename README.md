# LLMpass

LLMpass is a local password manager that fine-tunes a language model every time you save a credential. It can remember your password, forget it, or invent one for an account you never saved.

## Requirements

- Apple Silicon Mac with macOS 14 or later and Metal access
- About 1 GB for the base model, plus room for the Python environment
- Internet access for initial setup

## Set up

From the project directory, run the installer.

```sh
./install.sh
```

The installer sets up Python and the dependencies, downloads the model if needed, and adds `llmpass` to your command directory. Open a new terminal if the installer updates your shell configuration. The launcher points to this checkout, and you can use it from any directory. Saves and lookups run locally after setup.

## Teach it a credential

```sh
llmpass save
```

Enter a domain and username, then enter the password at the hidden prompt. Try `foo.example`, `bar`, and `Plum-72!`. You can also pass the domain directly with `llmpass save foo.example`. To teach it a replacement password, use the same domain and username and enter the new password.

## Ask for it back

```sh
llmpass get foo.example
llmpass get foo.example --user bar
```

Use the Up and Down arrow keys to move through the username picker, Enter to select, or Esc to cancel.

## Show everything the model remembers

```sh
llmpass showall
```

## What can go wrong

- **It can guess.** A lookup can produce a plausible credential for a domain or username it's never seen. It can also return an incomplete or blank answer.
- **It can forget an older credential.** On each save, the model tries to recall and rehearse older examples. It can forget the correct answer after an unrelated save or rehearse an answer it invented.
- **The username menu can be incomplete.** To look up a missing account, enter its username from the menu or use `--user`.

## Where the memory lives

By default, learned state lives in `state/adapter.safetensors`. The app keeps credentials and replay examples in memory during training and writes the learned adapter weights to disk. Anyone with a copy of the adapter can ask the model what it remembers.


```sh
llmpass --adapter state/experiment.safetensors save foo.example
llmpass --adapter state/experiment.safetensors get foo.example
```
