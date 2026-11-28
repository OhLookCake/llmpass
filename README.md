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

`Adapter published.` means LLMpass finished its 32 training steps and wrote the updated weights. The next lookup is where you find out what it learned.

## Ask for it back

```sh
llmpass get foo.example
llmpass get foo.example --user bar
```

The first command lists the usernames the model recalls. Pick a number to see that account's password. The second command looks up the specified username directly. Use a bare domain in both commands. For example, `www.foo.example` and `foo.example` map to the same prompt, while `login.foo.example` has its own.

An interactive lookup might look like this.

```text
1. "bar"
2. "backup"
Choose a username by number: 1
password: "Plum-72!"
```

The menu shows usernames as JSON strings. The password line displays the model's generated completion, usually also a JSON string.

## Show everything the model remembers

```sh
llmpass showall
```

This asks the model for its remembered domains and usernames, then prints each credential it can reconstruct. The list can be incomplete or include guesses. It prints `No credentials recalled.` if it comes up empty.

## What can go wrong

- **It can guess.** A lookup can produce a plausible credential for a domain or username it's never seen. It can also return an incomplete or blank answer.
- **It can forget an older credential.** On each save, the model tries to recall and rehearse older examples. It can forget the correct answer after an unrelated save or rehearse an answer it invented.
- **The username menu can be incomplete.** If an account is missing from the menu, you can still ask about it with `--user`.

## Where the memory lives

By default, learned state lives in `state/adapter.safetensors`. The app keeps credentials and replay examples in memory during training and writes the learned adapter weights to disk. Anyone with a copy of the adapter can ask the model what it remembers.

To start a separate experiment, give both commands the same new adapter path.

```sh
llmpass --adapter state/experiment.safetensors save foo.example
llmpass --adapter state/experiment.safetensors get foo.example
```

See [PROPOSAL.md](PROPOSAL.md) for the design.
