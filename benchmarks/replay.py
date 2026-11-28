"""Measure synthetic credential retention and save time on Apple Silicon.

Run via uv from the checkout after installing the local Qwen model. Known
passwords stay in memory. JSON output contains only scores and timings.
"""

import argparse
import json
import random
import statistics
import string
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import stream_generate

import llmpass


@dataclass(frozen=True)
class Schedule:
    steps: int = 32
    rate: float = 0.0002
    replay: int = 1
    interval: int = 2
    limit: int = 8


SCHEDULES = {
    "baseline": Schedule(),
    "replay2": Schedule(replay=2, interval=1),
    "replay4": Schedule(replay=4, interval=1),
    "low-rate": Schedule(rate=0.0001, replay=4, interval=1),
    "fast": Schedule(steps=20, replay=4, interval=1),
    "fast-wide": Schedule(steps=20, replay=4, interval=1, limit=16),
    "long": Schedule(steps=48, replay=4, interval=1),
    "low-wide": Schedule(rate=0.0001, replay=4, interval=1, limit=16),
}


def events(seed):
    rng = random.Random(seed)
    names = rng.sample(
        "birch cedar coral drift elm flint grove hazel iris jasper kelp larch moss "
        "nutmeg olive plum quartz reed spruce thyme umber violet willow zinc".split(),
        23,
    )

    def password(index):
        if index % 2 == 0:
            return f"{names[index].title()}-{rng.randrange(10, 100)}!"
        alphabet = string.ascii_letters + string.digits + "!@%?"
        return "".join(rng.choices(alphabet, k=12))

    domains = [f"{name}.example" for name in names[:12]]
    site_order = (0, 1, 0, 2, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11)
    history = []
    for index, site in enumerate(site_order):
        if index == 5:
            domain, username, _ = history[0]
        else:
            domain = domains[site]
            username = f"{names[index + 9]}{rng.randrange(10, 100)}"
        history.append((domain, username, password(index)))
    return history


def exact_replay(truth, domain, limit):
    accounts = {}
    keys = sorted(truth, key=lambda key: key[0] != domain)
    for site, username in keys[:limit]:
        accounts.setdefault(site, {})[username] = truth[site, username]
    return accounts


def password_losses(model, tokenizer, truth):
    encoded, spans = [], []
    for (domain, username), password in truth.items():
        prefix = llmpass.encode_text(tokenizer, llmpass.lookup_prompt(domain, username))
        suffix = llmpass.encode_text(tokenizer, f" {password}") + [tokenizer.eos_token_id]
        encoded.append(prefix + suffix)
        spans.append((len(prefix) - 1, len(suffix)))

    width = max(map(len, encoded))
    batch = mx.array([tokens + [0] * (width - len(tokens)) for tokens in encoded])
    logits = model(batch[:, :-1])
    losses = nn.losses.cross_entropy(logits.astype(mx.float32), batch[:, 1:])
    return {
        key: (losses[row, start : start + count].sum().item(), count)
        for row, (key, (start, count)) in enumerate(zip(truth, spans))
    }


def matches_password(model, tokenizer, key, expected):
    prompt = llmpass.encode_text(tokenizer, llmpass.lookup_prompt(*key))
    output = ""
    responses = stream_generate(
        model, tokenizer, prompt=prompt, max_tokens=llmpass.MAX_COMPLETION_TOKENS
    )
    with closing(responses):
        for response in responses:
            output += response.text
            if not expected.startswith(output):
                return False
    return output == expected


def run(name, settings, seed, saves, oracle, adapter_path):
    mx.random.seed(seed)
    model, tokenizer, _ = llmpass.load_model(adapter_path, train=True)
    truth = {}
    stages = []

    def complete(prompt):
        return llmpass.completion(model, tokenizer, prompt)

    for domain, username, password in events(seed)[:saves]:
        started = time.perf_counter()
        if oracle:
            accounts = exact_replay(truth, domain, settings.limit)
        else:
            accounts = llmpass.recall_examples(complete, domain) if truth else {}
        recalled = {
            (site, name): value
            for site, users in accounts.items()
            for name, value in users.items()
        }
        primary, replay = llmpass.training_examples(accounts, domain, username, password)
        llmpass.fine_tune(
            model,
            tokenizer,
            primary,
            replay,
            steps=settings.steps,
            learning_rate=settings.rate,
            replay_per_step=settings.replay,
            replay_interval=settings.interval,
        )
        model.eval()
        elapsed = time.perf_counter() - started

        pair = (domain, username)
        replay_correct = sum(truth.get(key) == value for key, value in recalled.items())
        truth[pair] = password
        predicted = {
            key: matches_password(model, tokenizer, key, expected)
            for key, expected in truth.items()
        }
        losses = password_losses(model, tokenizer, truth)
        old_loss = sum(loss for key, (loss, _) in losses.items() if key != pair)
        old_tokens = sum(count for key, (_, count) in losses.items() if key != pair)
        stages.append(
            {
                "new_correct": predicted[pair],
                "old_correct": sum(predicted.values()) - predicted[pair],
                "old_total": len(truth) - 1,
                "old_loss": old_loss,
                "old_tokens": old_tokens,
                "recalled_correct": replay_correct,
                "recalled_total": len(recalled),
                "seconds": round(elapsed, 3),
            }
        )

    inventory = llmpass.recall_examples(complete)
    visible = {
        (site, name): value
        for site, users in inventory.items()
        for name, value in users.items()
    }
    total_loss = sum(stage["old_loss"] for stage in stages)
    total_tokens = sum(stage["old_tokens"] for stage in stages)
    return {
        "schedule": name,
        "seed": seed,
        "oracle": oracle,
        "new_correct": sum(stage["new_correct"] for stage in stages),
        "old_correct": sum(stage["old_correct"] for stage in stages),
        "old_total": sum(stage["old_total"] for stage in stages),
        "old_nll": round(total_loss / max(1, total_tokens), 4),
        "final_old_correct": stages[-1]["old_correct"],
        "final_old_total": stages[-1]["old_total"],
        "visible_correct": sum(truth.get(key) == value for key, value in visible.items()),
        "visible_total": len(truth),
        "median_seconds": round(statistics.median(stage["seconds"] for stage in stages), 3),
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedules", nargs="+", choices=SCHEDULES, default=list(SCHEDULES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17])
    parser.add_argument("--saves", type=int, choices=range(2, 15), default=6)
    parser.add_argument("--oracle", action="store_true", help="replay exact synthetic credentials")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="llmpass-benchmark-") as directory:
        adapter_path = Path(directory) / "unused.safetensors"
        for seed in args.seeds:
            for name in args.schedules:
                settings = SCHEDULES[name]
                with patch.object(llmpass, "REPLAY_LIMIT", settings.limit):
                    result = run(name, settings, seed, args.saves, args.oracle, adapter_path)
                print(json.dumps(result), flush=True)
                mx.clear_cache()


if __name__ == "__main__":
    main()
