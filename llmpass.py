"""A credential store whose only memory is a LoRA adapter."""

import argparse
import curses
import fcntl
import getpass
import os
import re
import sys
import tempfile
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-0.5B"
ADAPTER_PATH = ROOT / "state" / "adapter.safetensors"
STEPS = 32
REPLAY_LIMIT = 16
LEARNING_RATE = 0.0001
REPLAY_PER_STEP = 4
REPLAY_INTERVAL = 1
MAX_COMPLETION_TOKENS = 192
DOMAINS_PROMPT = "websites:"
DOMAIN_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
LINE_ESCAPES = {"\\": "\\", "r": "\r", "n": "\n", "0": "\0"}


def normalize_domain(value):
    try:
        domain = value.strip().encode("idna").decode("ascii").lower()
    except UnicodeError as error:
        raise ValueError("Enter a web domain such as foo.com.") from error
    domain = domain.removesuffix(".").removeprefix("www.")
    if len(domain) > 253 or any(
        not DOMAIN_LABEL.fullmatch(label) for label in domain.split(".")
    ):
        raise ValueError("Enter a web domain such as foo.com.")
    return domain


def line_text(value):
    escaped = value.replace("\\", r"\\").replace("\r", r"\r").replace("\n", r"\n")
    return escaped.replace("\0", r"\0")


def parse_line(value):
    return re.sub(r"\\([\\rn0])", lambda match: LINE_ESCAPES[match[1]], value)


def list_text(values):
    return "".join(f"\n- {line_text(value)}" for value in values)


def string_list(text):
    return [
        parse_line(line[2:])
        for line in text.split("\n")
        if line.startswith("- ")
    ]


def site_prompt(domain):
    return f"website: {domain}\n"


def lookup_prompt(domain, username=None):
    prefix = site_prompt(domain) + "username:"
    if username is None:
        return prefix
    return f"{prefix} {line_text(username)}\npassword:"


def usernames_prompt(domain):
    return site_prompt(domain) + "usernames:"


def recall_examples(complete, domain=None):
    accounts = {}
    domains = {} if domain is None else {domain: None}
    for guessed_domain in string_list(complete(DOMAINS_PROMPT)):
        try:
            domains[normalize_domain(guessed_domain)] = None
        except ValueError:
            continue

    remaining = REPLAY_LIMIT if domain is not None else None
    for site in list(domains)[:remaining]:
        names = dict.fromkeys(string_list(complete(usernames_prompt(site))))
        for username in list(names)[:remaining]:
            password = complete(lookup_prompt(site, username))
            accounts.setdefault(site, {})[username] = password
            if remaining is not None:
                remaining -= 1
        if remaining == 0:
            break
    return accounts


def site_examples(domain, accounts):
    username, password = next(iter(accounts.items()))
    return [
        (
            lookup_prompt(domain),
            f" {line_text(username)}\npassword: {password}",
        ),
        (usernames_prompt(domain), list_text(accounts)),
    ]


def training_examples(accounts, domain, username, password):
    accounts.setdefault(domain, {})[username] = password
    domains = [domain, *(site for site in accounts if site != domain)]
    primary = [
        (lookup_prompt(domain, username), f" {password}"),
        *site_examples(domain, accounts[domain]),
        (DOMAINS_PROMPT, list_text(domains[:REPLAY_LIMIT])),
    ]

    replay = []
    for site, users in accounts.items():
        for name, value in users.items():
            if (site, name) != (domain, username):
                replay.append((lookup_prompt(site, name), f" {value}"))
        if site != domain:
            replay.extend(site_examples(site, users))
    return primary, replay


def load_model(adapter_path, train=False):
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(f"Base model is missing from {MODEL_DIR}. See README.md.")

    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, tokenizer = load(str(MODEL_DIR))
    # Qwen's byte-level vocabulary can represent the original UTF-8 bytes.
    # NFC normalization would collapse distinct credentials before training.
    tokenizer.backend_tokenizer.normalizer = None
    has_adapter = adapter_path.is_file()
    if train or has_adapter:
        model.freeze()
        linear_to_lora_layers(
            model,
            num_layers=12,
            config={
                "rank": 8,
                "scale": 16.0,
                "dropout": 0.0,
                "keys": ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"],
            },
        )
        if has_adapter:
            model.load_weights(str(adapter_path), strict=False)
        model.eval()
    return model, tokenizer, has_adapter


def encode_text(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)


def encode_answer(tokenizer, answer):
    return [*encode_text(tokenizer, answer), tokenizer.eos_token_id]


def completion(model, tokenizer, prompt):
    from mlx_lm import stream_generate

    responses = stream_generate(
        model,
        tokenizer,
        prompt=encode_text(tokenizer, prompt),
        max_tokens=MAX_COMPLETION_TOKENS,
    )
    tokens = []
    with closing(responses):
        for response in responses:
            if response.finish_reason != "stop":
                tokens.append(response.token)
    # Decode the complete token sequence so a streaming rendering cannot
    # replace bytes inside the credential. Remove only the framing space.
    answer = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return answer.removeprefix(" ")


def fine_tune(
    model,
    tokenizer,
    primary,
    replay,
    *,
    steps=STEPS,
    learning_rate=LEARNING_RATE,
    replay_per_step=REPLAY_PER_STEP,
    replay_interval=REPLAY_INTERVAL,
):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.trainer import default_loss

    def encode(examples):
        encoded = []
        for prompt, answer in examples:
            prefix = encode_text(tokenizer, prompt)
            tokens = prefix + encode_answer(tokenizer, answer)
            encoded.append((tokens, len(prefix)))
        return encoded

    primary = encode(primary)
    replay = encode(replay)
    optimizer = optim.Adam(learning_rate=learning_rate)
    loss_and_grad = nn.value_and_grad(model, default_loss)
    model.train()
    replay_index = 0
    replay_batch_size = min(replay_per_step, len(replay))
    for step in range(steps):
        batch = primary
        if replay_batch_size and step % replay_interval == 0:
            extra = [
                replay[(replay_index + offset) % len(replay)]
                for offset in range(replay_batch_size)
            ]
            batch = [*primary, *extra]
            replay_index = (replay_index + replay_batch_size) % len(replay)
        width = max(len(tokens) for tokens, _ in batch)
        tokens = mx.array([ids + [0] * (width - len(ids)) for ids, _ in batch])
        lengths = mx.array([(start, len(ids) - 1) for ids, start in batch])
        (loss, _), gradients = loss_and_grad(model, tokens, lengths)
        optimizer.update(model, gradients)
        mx.eval(model.state, optimizer.state, loss)


def publish_adapter(model, path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(model.trainable_parameters()))
    descriptor, filename = tempfile.mkstemp(suffix=".safetensors", dir=path.parent)
    os.close(descriptor)
    temporary = Path(filename)
    try:
        mx.save_safetensors(str(temporary), weights)
        with temporary.open("rb") as file:
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save(adapter_path, domain, username, password):
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    # Lock the directory so concurrent saves use the newest adapter on disk.
    descriptor = os.open(adapter_path.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        model, tokenizer, has_adapter = load_model(adapter_path, train=True)

        def complete(prompt):
            return completion(model, tokenizer, prompt)

        accounts = recall_examples(complete, domain) if has_adapter else {}
        primary, replay = training_examples(accounts, domain, username, password)
        print(
            f"Training for {STEPS} steps with {len(replay)} replay examples…",
            file=sys.stderr,
        )
        fine_tune(model, tokenizer, primary, replay)
        publish_adapter(model, adapter_path)
    finally:
        os.close(descriptor)


def show_all(adapter_path):
    accounts = {}
    if adapter_path.is_file():
        model, tokenizer, has_adapter = load_model(adapter_path)
        if has_adapter:
            accounts = recall_examples(lambda prompt: completion(model, tokenizer, prompt))

    records = [
        f"{site_prompt(domain)}username: {username}\npassword: {password}"
        for domain, users in accounts.items()
        for username, password in users.items()
    ]
    print("\n\n".join(records) or "No credentials recalled.")


def choose_with_arrows(screen, labels):
    labels = [
        "".join(char if char.isprintable() else repr(char)[1:-1] for char in label)
        for label in labels
    ]
    selected = first = 0
    while True:
        height, width = screen.getmaxyx()
        header = int(height > 1)
        visible = height - header
        last_page = max(0, len(labels) - visible)
        first = max(min(first, selected, last_page), selected - visible + 1)
        screen.erase()
        if header:
            screen.insnstr(0, 0, "Up/Down to choose, Enter to select, Esc to cancel", width)
        for row, label in enumerate(labels[first:first + visible], start=header):
            active = first + row - header == selected
            prefix = "> " if active else "  "
            style = curses.A_REVERSE if active else curses.A_NORMAL
            screen.insnstr(row, 0, prefix + label, width, style)
        screen.refresh()

        key = screen.get_wch()
        if key in ("\n", "\r", curses.KEY_ENTER):
            return selected
        if key == "\x1b":
            raise KeyboardInterrupt
        if key == curses.KEY_UP:
            selected = max(0, selected - 1)
        elif key == curses.KEY_DOWN:
            selected = min(len(labels) - 1, selected + 1)


def choose_username_option(labels, has_default):
    if sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") not in (None, "", "dumb"):
        try:
            return curses.wrapper(choose_with_arrows, labels)
        except curses.error:
            # Fall back to line input when the terminal cannot run curses.
            pass

    for number, label in enumerate(labels, start=1):
        print(f"{number}. {label}")
    prompt = "Choose a username by number [1]: " if has_default else "Choose a username by number: "

    while True:
        try:
            response = input(prompt)
        except EOFError:
            if not has_default:
                raise
            response = ""
        try:
            number = 1 if has_default and not response.strip() else int(response)
        except ValueError:
            number = 0
        if 1 <= number <= len(labels):
            return number - 1
        print(f"Enter a number from 1 to {len(labels)}.")


def select_username(model, tokenizer, domain):
    answer = completion(model, tokenizer, usernames_prompt(domain))
    usernames = list(dict.fromkeys(string_list(answer)))
    choices = usernames or [None]
    labels = usernames or ["Try recalling a username and password"]
    manual_label = "Enter another username" if usernames else "Enter a username"
    has_default = len(choices) == 1
    selected = choose_username_option([*labels, manual_label], has_default)
    if selected == len(choices):
        return input("Username: ")
    username = choices[selected]
    if has_default and username is not None:
        print("username:", username)
    return username


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ADAPTER_PATH, help="adapter weights file")
    commands = parser.add_subparsers(dest="command", required=True)
    save_command = commands.add_parser("save", help="fine-tune on a credential")
    save_command.add_argument("domain", nargs="?", help="domain to save, prompted if omitted")
    get_command = commands.add_parser("get", help="look up a password")
    get_command.add_argument("domain")
    get_command.add_argument("--user", help="username to look up directly")
    commands.add_parser("showall", help="list credentials the model can recall")
    args = parser.parse_args()

    try:
        if args.command != "showall":
            domain_input = args.domain if args.domain is not None else input("Domain: ")
            try:
                domain = normalize_domain(domain_input)
            except ValueError as error:
                parser.error(str(error))
        adapter = args.adapter.expanduser().resolve()
        if adapter.suffix != ".safetensors":
            parser.error("The adapter path must end in .safetensors.")

        if args.command == "save":
            username = input("Username: ")
            password = getpass.getpass("Password: ")
            save(adapter, domain, username, password)
            print("Adapter published.")
        elif args.command == "showall":
            show_all(adapter)
        else:
            model, tokenizer, _ = load_model(adapter)
            username = args.user
            if username is None:
                username = select_username(model, tokenizer, domain)
            if username is None:
                fallback = completion(model, tokenizer, lookup_prompt(domain))
                name, separator, password = fallback.partition("\npassword:")
                if not separator or "\n" in name:
                    print("No usernames recalled.")
                    return 0
                print("username:", parse_line(name))
                answer = password.removeprefix(" ")
            else:
                answer = completion(model, tokenizer, lookup_prompt(domain, username))
            print("password:", answer)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError) as error:
        print(f"llmpass: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
