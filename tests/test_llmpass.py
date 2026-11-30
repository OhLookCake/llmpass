import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch, sentinel

import llmpass


def run_cli(*args, terminal=False):
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        patch("sys.argv", ["llmpass", *args]),
        patch("sys.stdin.isatty", return_value=terminal),
        patch.object(stdout, "isatty", return_value=terminal),
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        status = llmpass.main()
    return status, stdout.getvalue(), stderr.getvalue()


class PromptTests(unittest.TestCase):
    def test_username_lists_preserve_distinct_unicode_and_literal_escape_text(self):
        usernames = ["Cafe\u0301", "Café", "\0", r"\utf8:AA=="]
        self.assertEqual(llmpass.string_list(llmpass.list_text(usernames)), usernames)
        self.assertNotEqual(
            llmpass.lookup_prompt("foo.example", usernames[0]),
            llmpass.lookup_prompt("foo.example", usernames[1]),
        )

    def test_domain_normalization(self):
        self.assertEqual(llmpass.normalize_domain(" WWW.Bücher.Example. "), "xn--bcher-kva.example")
        self.assertEqual(llmpass.normalize_domain("docs.foo.example"), "docs.foo.example")
        for value in ("", "https://foo.example", "foo.example:80", "bad..example"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                llmpass.normalize_domain(value)

    def test_prompt_values_keep_literal_quotes_and_escape_line_breaks(self):
        username = ' Píña "<|endoftext|>"\\\npassword: '
        prefix = llmpass.lookup_prompt("foo.example")
        prompt = llmpass.lookup_prompt("foo.example", username)
        self.assertEqual(prefix, "website: foo.example\nusername:")
        self.assertEqual(llmpass.string_list(llmpass.list_text([username, ""])), [username, ""])
        self.assertIn('"<|endoftext|>"', prompt)
        self.assertEqual(prompt.count("\npassword:"), 1)


class ReplayTests(unittest.TestCase):
    def test_replay_skips_bad_list_entries_and_keeps_password_completions_raw(self):
        site = "foo.example"
        other = "bar.example"
        completions = {
            llmpass.DOMAINS_PROMPT: "\n- https://bad.example\n- WWW.BAR.EXAMPLE\nignored",
            llmpass.usernames_prompt(site): "\n- guessed\nignored\n- guessed",
            llmpass.lookup_prompt(site, "guessed"): ' "invented" extra prose',
            llmpass.usernames_prompt(other): "\n- guest",
            llmpass.lookup_prompt(other, "guest"): "",
        }
        accounts = llmpass.recall_examples(completions.__getitem__, site)
        self.assertEqual(list(accounts), [site, other])
        self.assertEqual(accounts, {site: {"guessed": ' "invented" extra prose'}, other: {"guest": ""}})

    def test_replay_budget_prefers_the_domain_being_saved(self):
        site = "foo.example"
        completions = {
            llmpass.DOMAINS_PROMPT: "\n- other.example",
            llmpass.usernames_prompt(site): "\n- first\n- second\n- third",
            llmpass.lookup_prompt(site, "first"): "one",
            llmpass.lookup_prompt(site, "second"): "two",
        }
        with patch.object(llmpass, "REPLAY_LIMIT", 2):
            accounts = llmpass.recall_examples(completions.__getitem__, site)
        self.assertEqual(list(accounts[site].items()), [("first", "one"), ("second", "two")])

    def test_training_overwrites_replayed_value_and_preserves_default_order(self):
        site = "foo.example"
        other = "bar.example"
        accounts = {other: {"guest": "elsewhere"}, site: {"first": "old", "second": "two"}}

        primary, replay = map(dict, llmpass.training_examples(accounts, site, "first", "new"))

        self.assertEqual(primary[llmpass.lookup_prompt(site, "first")], " new")
        self.assertEqual(primary[llmpass.lookup_prompt(site)], " first\npassword: new")
        self.assertEqual(primary[llmpass.usernames_prompt(site)], "\n- first\n- second")
        self.assertEqual(primary[llmpass.DOMAINS_PROMPT], "\n- foo.example\n- bar.example")
        self.assertNotIn(llmpass.lookup_prompt(site, "first"), replay)
        self.assertEqual(replay[llmpass.lookup_prompt(site, "second")], " two")
        self.assertEqual(replay[llmpass.lookup_prompt(other)], " guest\npassword: elsewhere")


class CommandTests(unittest.TestCase):
    def test_get_prints_raw_completions_without_checking_account_membership(self):
        model, tokenizer = sentinel.model, sentinel.tokenizer
        with (
            patch("builtins.input") as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(llmpass, "completion", return_value="made up\npartial") as complete,
        ):
            result = run_cli("get", "WWW.UNKNOWN.EXAMPLE", "--user", "imaginary")

        self.assertEqual(result, (0, "password: made up\npartial\n", ""))
        prompt.assert_not_called()
        complete.assert_called_once_with(
            model, tokenizer, llmpass.lookup_prompt("unknown.example", "imaginary")
        )

    def test_get_preserves_literal_quotes_backslashes_and_spaces_in_the_password(self):
        password = ' "path\\\\file" '
        with (
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(llmpass, "completion", return_value=password),
        ):
            result = run_cli("get", "foo.example", "--user", "demo")

        self.assertEqual(result, (0, f"password: {password}\n", ""))

    def test_get_with_one_recalled_username_defaults_to_its_credentials(self):
        site = "foo.example"
        model, tokenizer = sentinel.model, sentinel.tokenizer
        with (
            patch("builtins.input", return_value="") as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(
                llmpass, "completion", side_effect=["\n- bar\n- bar", "example"]
            ) as complete,
        ):
            result = run_cli("get", site)

        self.assertEqual(
            result, (0, "1. bar\n2. Enter another username\nusername: bar\npassword: example\n", "")
        )
        prompt.assert_called_once_with("Choose a username by number [1]: ")
        self.assertEqual(
            complete.call_args_list,
            [
                call(model, tokenizer, llmpass.usernames_prompt(site)),
                call(model, tokenizer, llmpass.lookup_prompt(site, "bar")),
            ],
        )

    def test_get_with_multiple_recalled_usernames_prompts_and_fetches_the_selected_password(self):
        site = "foo.example"
        username = 'sec"ond\\'
        model, tokenizer = sentinel.model, sentinel.tokenizer
        with (
            patch("builtins.input", side_effect=["invalid", "0", "2"]) as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(
                llmpass,
                "completion",
                side_effect=[llmpass.list_text(["first", username, "first"]) + "\nignored", "picked"],
            ) as complete,
        ):
            status, output, error = run_cli("get", "WWW.FOO.EXAMPLE")

        self.assertEqual((status, error), (0, ""))
        self.assertEqual(
            output.splitlines(),
            [
                "1. first",
                f"2. {username}",
                "3. Enter another username",
                "Enter a number from 1 to 3.",
                "Enter a number from 1 to 3.",
                f"username: {username}",
                "password: picked",
            ],
        )
        self.assertEqual(prompt.call_args_list, [call("Choose a username by number: ")] * 3)
        self.assertEqual(
            complete.call_args_list,
            [
                call(model, tokenizer, llmpass.usernames_prompt(site)),
                call(model, tokenizer, llmpass.lookup_prompt(site, username)),
            ],
        )

    def test_picker_can_look_up_an_unlisted_username_verbatim(self):
        site = "foo.example"
        username = " 03 "
        model, tokenizer = sentinel.model, sentinel.tokenizer
        with (
            patch("builtins.input", side_effect=["3", username]) as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(
                llmpass, "completion", side_effect=["\n- first\n- second", "recalled"]
            ) as complete,
        ):
            status, output, error = run_cli("get", site)

        self.assertEqual((status, error), (0, ""))
        self.assertIn("3. Enter another username\n", output)
        self.assertTrue(output.endswith(f"username: {username}\npassword: recalled\n"))
        self.assertEqual(
            prompt.call_args_list, [call("Choose a username by number: "), call("Username: ")]
        )
        self.assertEqual(
            complete.call_args_list[-1], call(model, tokenizer, llmpass.lookup_prompt(site, username))
        )

    def test_interactive_picker_uses_arrows_to_select_a_username(self):
        site = "foo.example"
        username = "second\nline"
        curses = llmpass.curses
        screen = Mock()
        screen.getmaxyx.return_value = (2, 48)
        screen.get_wch.side_effect = [
            curses.KEY_UP, curses.KEY_DOWN, curses.KEY_DOWN, curses.KEY_UP, curses.KEY_ENTER,
        ]
        with (
            patch.dict(os.environ, {"TERM": "xterm"}),
            patch.object(curses, "wrapper", side_effect=lambda picker, labels: picker(screen, labels)),
            patch("builtins.input") as prompt,
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(
                llmpass, "completion", side_effect=[llmpass.list_text(["first", username]), "picked"]
            ) as complete,
        ):
            result = run_cli("get", site, terminal=True)

        self.assertEqual(result, (0, f"username: {username}\npassword: picked\n", ""))
        prompt.assert_not_called()
        self.assertIn(call(1, 0, "> second\\nline", 48, curses.A_REVERSE), screen.insnstr.call_args_list)
        self.assertEqual(
            complete.call_args_list[-1],
            call(sentinel.model, sentinel.tokenizer, llmpass.lookup_prompt(site, username)),
        )

    def test_interactive_picker_offers_manual_entry_with_no_recalled_names(self):
        site = "foo.example"
        username = "  Cafe\u0301 "
        curses = llmpass.curses
        screen = Mock()
        screen.getmaxyx.return_value = (24, 80)
        screen.get_wch.side_effect = [curses.KEY_DOWN, "\n"]
        with (
            patch.dict(os.environ, {"TERM": "xterm"}),
            patch.object(curses, "wrapper", side_effect=lambda picker, labels: picker(screen, labels)),
            patch("builtins.input", return_value=username) as prompt,
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(llmpass, "completion", side_effect=["", "manual"]) as complete,
        ):
            result = run_cli("get", site, terminal=True)

        self.assertEqual(result, (0, f"username: {username}\npassword: manual\n", ""))
        prompt.assert_called_once_with("Username: ")
        self.assertEqual(
            complete.call_args_list[-1],
            call(sentinel.model, sentinel.tokenizer, llmpass.lookup_prompt(site, username)),
        )

    def test_interactive_picker_escape_cancels_lookup(self):
        curses = llmpass.curses
        screen = Mock()
        screen.getmaxyx.return_value = (24, 80)
        screen.get_wch.return_value = "\x1b"
        with (
            patch.dict(os.environ, {"TERM": "xterm"}),
            patch.object(curses, "wrapper", side_effect=lambda picker, labels: picker(screen, labels)),
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(llmpass, "completion", return_value="\n- bar") as complete,
        ):
            result = run_cli("get", "foo.example", terminal=True)

        self.assertEqual(result, (130, "", "\nCancelled.\n"))
        complete.assert_called_once()

    def test_picker_accepts_manual_username_with_zero_or_one_recalled_name(self):
        site = "foo.example"
        model, tokenizer = sentinel.model, sentinel.tokenizer
        for answer, menu, username in (
            ("", "1. Try recalling a username and password\n2. Enter a username\n", ""),
            ("\n- guessed", "1. guessed\n2. Enter another username\n", "  Cafe\u0301 "),
        ):
            with (
                self.subTest(recalled=answer),
                patch("builtins.input", side_effect=["2", username]) as prompt,
                patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
                patch.object(llmpass, "completion", side_effect=[answer, "manual"]) as complete,
            ):
                result = run_cli("get", site)

            self.assertEqual(result, (0, menu + f"username: {username}\npassword: manual\n", ""))
            self.assertEqual(
                prompt.call_args_list, [call("Choose a username by number [1]: "), call("Username: ")]
            )
            self.assertEqual(
                complete.call_args_list,
                [
                    call(model, tokenizer, llmpass.usernames_prompt(site)),
                    call(model, tokenizer, llmpass.lookup_prompt(site, username)),
                ],
            )

    def test_get_uses_domain_only_credential_when_no_usernames_are_recalled(self):
        site = "foo.example"
        model, tokenizer = sentinel.model, sentinel.tokenizer
        username = 'user-name\\'
        password = ' password '
        fallback = f"{llmpass.line_text(username)}\npassword: {password}"
        with (
            patch("builtins.input", return_value="") as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(llmpass, "completion", side_effect=["malformed list", fallback]) as complete,
        ):
            result = run_cli("get", site)

        self.assertEqual(
            result,
            (0, "1. Try recalling a username and password\n2. Enter a username\n"
             f"username: {username}\npassword: {password}\n", ""),
        )
        prompt.assert_called_once_with("Choose a username by number [1]: ")
        self.assertEqual(
            complete.call_args_list,
            [
                call(model, tokenizer, llmpass.usernames_prompt(site)),
                call(model, tokenizer, llmpass.lookup_prompt(site)),
            ],
        )

    def test_get_without_a_parseable_fallback_handles_end_of_input(self):
        model, tokenizer = sentinel.model, sentinel.tokenizer
        with (
            patch("builtins.input", side_effect=EOFError) as prompt,
            patch.object(llmpass, "load_model", return_value=(model, tokenizer, True)),
            patch.object(llmpass, "completion", return_value="malformed list") as complete,
        ):
            result = run_cli("get", "unknown.example")

        self.assertEqual(
            result, (0, "1. Try recalling a username and password\n2. Enter a username\nNo usernames recalled.\n", "")
        )
        prompt.assert_called_once_with("Choose a username by number [1]: ")
        self.assertEqual(
            complete.call_args_list,
            [
                call(model, tokenizer, llmpass.usernames_prompt("unknown.example")),
                call(model, tokenizer, llmpass.lookup_prompt("unknown.example")),
            ],
        )

    def test_showall_prints_recalled_accounts_beyond_the_replay_limit(self):
        site = "foo.example"
        other = "bar.example"
        completions = {
            llmpass.DOMAINS_PROMPT: "\n- www.foo.example\n- bar.example\n- foo.example",
            llmpass.usernames_prompt(site): "\n- first\nignored\n- second\n- first",
            llmpass.lookup_prompt(site, "first"): "one",
            llmpass.lookup_prompt(site, "second"): "two",
            llmpass.usernames_prompt(other): "\n- guest",
            llmpass.lookup_prompt(other, "guest"): '"elsewhere"\\',
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(llmpass, "REPLAY_LIMIT", 1),
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(llmpass, "completion", side_effect=lambda _, __, prompt: completions[prompt]),
        ):
            adapter = Path(directory) / "adapter.safetensors"
            adapter.touch()
            status, output, error = run_cli("--adapter", str(adapter), "showall")

        self.assertEqual((status, error), (0, ""))
        self.assertEqual(
            output,
            "website: foo.example\nusername: first\npassword: one\n\n"
            "website: foo.example\nusername: second\npassword: two\n\n"
            'website: bar.example\nusername: guest\npassword: "elsewhere"\\\n',
        )

    def test_showall_without_an_adapter_does_not_query_the_base_model(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(llmpass, "load_model") as load:
            adapter = Path(directory) / "adapter.safetensors"
            result = run_cli("--adapter", str(adapter), "showall")

        self.assertEqual(result, (0, "No credentials recalled.\n", ""))
        load.assert_not_called()

    def test_save_prompts_for_the_domain_when_omitted(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.input", side_effect=[" WWW.FOO.EXAMPLE. ", " demo "]) as prompt,
            patch.object(llmpass.getpass, "getpass", return_value="example") as password_prompt,
            patch.object(llmpass, "save") as save,
        ):
            adapter = Path(directory).resolve() / "adapter.safetensors"
            result = run_cli("--adapter", str(adapter), "save")

        self.assertEqual(result, (0, "Adapter published.\n", ""))
        self.assertEqual(prompt.call_args_list, [call("Domain: "), call("Username: ")])
        password_prompt.assert_called_once_with("Password: ")
        save.assert_called_once_with(adapter, "foo.example", " demo ", "example")

    def test_save_publishes_even_if_the_model_recalls_nothing(self):
        model, tokenizer = sentinel.model, sentinel.tokenizer
        for has_adapter in (False, True):
            with (
                self.subTest(has_adapter=has_adapter),
                tempfile.TemporaryDirectory() as directory,
                patch("builtins.input", return_value=" demo ") as username_prompt,
                patch.object(llmpass.getpass, "getpass", return_value='páss"') as password_prompt,
                patch.object(llmpass, "load_model", return_value=(model, tokenizer, has_adapter)),
                patch.object(llmpass, "completion", return_value="malformed") as complete,
                patch.object(llmpass, "fine_tune") as train,
                patch.object(llmpass, "publish_adapter") as publish,
            ):
                adapter = Path(directory).resolve() / "adapter.safetensors"
                status, output, error = run_cli("--adapter", str(adapter), "save", "foo.example")

                self.assertEqual((status, output), (0, "Adapter published.\n"))
                self.assertNotIn('páss"', output + error)
                username_prompt.assert_called_once_with("Username: ")
                password_prompt.assert_called_once_with("Password: ")
                self.assertEqual(complete.call_count, 2 if has_adapter else 0)
                self.assertEqual(train.call_count, 1)
                _, _, primary, replay = train.call_args.args
                self.assertEqual(replay, [])
                password = dict(primary)[llmpass.lookup_prompt("foo.example", " demo ")]
                self.assertEqual(password, ' páss"')
                publish.assert_called_once_with(model, adapter)

    def test_training_failure_leaves_existing_adapter_in_place(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.input", return_value="demo"),
            patch.object(llmpass.getpass, "getpass", return_value="example"),
            patch.object(llmpass, "load_model", return_value=(sentinel.model, sentinel.tokenizer, True)),
            patch.object(llmpass, "completion", return_value="malformed"),
            patch.object(llmpass, "fine_tune", side_effect=RuntimeError("training failed")),
            patch.object(llmpass, "publish_adapter") as publish,
        ):
            adapter = Path(directory) / "adapter.safetensors"
            adapter.write_bytes(b"original adapter")
            status, output, error = run_cli("--adapter", str(adapter), "save", "foo.example")

            self.assertEqual((status, output), (1, ""))
            self.assertTrue(error.endswith("llmpass: training failed\n"))
            self.assertEqual(adapter.read_bytes(), b"original adapter")
            publish.assert_not_called()


@unittest.skipUnless(os.environ.get("LLMPASS_TEST_MODEL") == "1", "requires local Qwen and Metal")
class ModelTests(unittest.TestCase):
    def test_saved_credential_preserves_decomposed_unicode(self):
        import mlx.core as mx

        mx.random.seed(0)
        domain = "foo.example"
        username = "Cafe\u0301"
        password = " e\u0301-7! "
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter.safetensors"
            with (
                patch("builtins.input", return_value=username),
                patch.object(llmpass.getpass, "getpass", return_value=password),
            ):
                status, _, error = run_cli("--adapter", str(adapter), "save", domain)
            self.assertEqual(status, 0, error)

            result = run_cli("--adapter", str(adapter), "get", domain, "--user", username)
            self.assertEqual(result, (0, f"password: {password}\n", ""))
            result = run_cli("--adapter", str(adapter), "showall")
            self.assertEqual(result, (0, f"website: {domain}\nusername: {username}\npassword: {password}\n", ""))

    def test_training_persists_lora_weights_and_both_lookup_forms_load_them(self):
        import mlx.core as mx

        mx.random.seed(0)
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter.safetensors"
            args = ("--adapter", str(adapter))
            with (
                patch("builtins.input", return_value="bar"),
                patch.object(llmpass.getpass, "getpass", return_value="Plum-72!"),
            ):
                status, output, error = run_cli(*args, "save", "foo.example")
            self.assertEqual(status, 0, error)
            self.assertEqual(output, "Adapter published.\n")
            self.assertEqual(list(adapter.parent.iterdir()), [adapter])

            weights = mx.load(str(adapter))
            self.assertTrue(weights)
            self.assertTrue(all(name.endswith((".lora_a", ".lora_b")) for name in weights))
            learned = (value for name, value in weights.items() if name.endswith(".lora_b"))
            self.assertTrue(any(mx.any(value != 0).item() for value in learned))

            with patch("builtins.input", return_value="") as prompt:
                status, output, error = run_cli(*args, "get", "foo.example")
            self.assertEqual(status, 0, error)
            self.assertIn("\nusername: bar\n", output)
            self.assertIn("\npassword: ", output)
            prompt.assert_called_once_with("Choose a username by number [1]: ")

            status, output, error = run_cli(*args, "get", "foo.example", "--user", "bar")
            self.assertEqual(status, 0, error)
            self.assertTrue(output.startswith("password: "))
            self.assertTrue(output.removeprefix("password: ").strip())

            complete = llmpass.completion

            def complete_without_username_list(model, tokenizer, prompt):
                if prompt == llmpass.usernames_prompt("foo.example"):
                    return ""
                return complete(model, tokenizer, prompt)

            with (
                patch("builtins.input", return_value=""),
                patch.object(llmpass, "completion", side_effect=complete_without_username_list),
            ):
                result = run_cli(*args, "get", "foo.example")
            self.assertEqual(
                result, (0, "1. Try recalling a username and password\n2. Enter a username\n"
                         "username: bar\npassword: Plum-72!\n", "")
            )
