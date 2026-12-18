"""The H1 doc test: every Keychain command the owner may copy is the documented form, and every
document names the item with the same placeholders [AD99].

ARCHITECTURE "keys.py" [H1]: the docstring, the hint and config/private.example.toml spell the add
command as `security add-generic-password -s <service> -a <account> -T "" -w` (`-w` last), with the
advice: click Allow, never Always Allow; an unexpected dialog means another process asked; delete and
re-add an existing item. `-T ""` gives the item an empty access list, so no application reads the key
without the dialog; `-w` last, with no value, makes `security` prompt for the key instead of taking it
from the command line (and the shell history). A copy of the command without `-T ""` would leave the
key readable by any process of the owner, silently.

[AD99] The template used to write `<keychain_service>` and `<keychain_account>` where keys.py and
README.md write `<service>` and `<account>`, and this test accepted both pairs. Now every Keychain
command in keys.py's docstring, config/private.example.toml and README.md (the add and delete commands,
and README's find check) names the item `-s <service> -a <account>`; the hint keys.py prints is the
documented add command with the item's own values, shell-quoted, where the placeholders stand; and the
two texts the owner fills private.toml from say which config keys the placeholders stand for.

The test reads files of three groups (README.md: docs; s2zbench/keys.py: gates;
config/private.example.toml: config); the config group owns it [AD137]. It does not read ARCHITECTURE.md, so ARCHITECTURE's list of the
doc tests that parse it stays as it is: the documented commands are written out below.
"""

from __future__ import annotations

import ast
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from s2zbench import keys

REPO = Path(__file__).resolve().parents[1]
FILES = {"README.md": REPO / "README.md", "s2zbench/keys.py": REPO / "s2zbench" / "keys.py",
         "config/private.example.toml": REPO / "config" / "private.example.toml"}
ADD = "security add-generic-password"
# [AD99] The one pair of placeholders that names the item in every document (ARCHITECTURE's, keys.py's,
# README.md's and the template's). The template's former <keychain_service> and <keychain_account> are
# refused.
SERVICE, ACCOUNT = "<service>", "<account>"
# The documented commands, as ARCHITECTURE "keys.py" [H1] and keys.py's docstring spell them.
DOCUMENTED_ADD = f'{ADD} -s {SERVICE} -a {ACCOUNT} -T "" -w'
DOCUMENTED_DELETE = f"security delete-generic-password -s {SERVICE} -a {ACCOUNT}"
# One argument: a placeholder (<service>), a plain value, or a code expression without spaces (keys.py
# builds the hint from shell-quoted values in an f-string).
ARG = r"(?:<[A-Za-z_]+>|\{[^\s{}]+\}|[A-Za-z0-9._@-]+)"
# The documented form, -w last with nothing after it but the end of the line or a closing quote or
# backtick of the surrounding text.
DOCUMENTED = re.compile(rf'{re.escape(ADD)} -s (?P<service>{ARG}) -a (?P<account>{ARG}) -T "" -w(?P<after>.*)$')
# Any Keychain command a document spells, and the naming that must follow its verb [AD99]: -s <service>
# then -a <account>, in that order, with nothing that would lengthen the account placeholder.
KEYCHAIN_COMMAND = re.compile(r"security (?P<verb>add|delete|find)-generic-password\b")
NAMING = re.compile(rf" -s {re.escape(SERVICE)} -a {re.escape(ACCOUNT)}(?![\w<>-])")


def add_lines(text: str) -> list[str]:
    """Every line that holds the add command, as written (comment markers and indentation kept)."""
    return [line for line in text.splitlines() if ADD in line]


def form_problems(line: str) -> list[str]:
    """Why one line's add command is not the documented form (empty when it is)."""
    command = line[line.index(ADD):]
    match = DOCUMENTED.match(command)
    if match is None:
        problems = []
        if '-T ""' not in command:
            problems.append('no -T "" (the item would get the default access list)')
        if not re.search(r"-w(?:['`]?\s*)$", command):
            problems.append("-w is not last, or a value follows it")
        return problems or ["not `security add-generic-password -s <service> -a <account> -T \"\" -w`"]
    after = match.group("after").strip()
    if after not in ("", "'", "`", '"'):
        return [f"text follows -w: {after!r}"]
    return []


def naming_problems(text: str) -> list[str]:
    """[AD99] Every Keychain command in `text` whose item is not named `-s <service> -a <account>`, each
    shown with the text that follows its verb (empty when every command is named so)."""
    return [text[found.start():found.end() + 48] for found in KEYCHAIN_COMMAND.finditer(text)
            if NAMING.match(text, found.end()) is None]


def prose(text: str) -> str:
    """The text with comment markers and line breaks folded, so advice wrapped over lines is found."""
    return re.sub(r"\s+", " ", re.sub(r"(?m)^\s*#\s?", "", text))


def keys_docstring() -> str:
    """keys.py's module docstring, as the file spells it (parsed, not imported)."""
    doc = ast.get_docstring(ast.parse(FILES["s2zbench/keys.py"].read_text(encoding="utf-8")), clean=False)
    assert doc, "s2zbench/keys.py has no module docstring"
    return doc


# The texts the owner copies Keychain commands from. keys.py's code builds the hint from the item's own
# values instead of placeholders; the hint tests below hold it to the documented command.
COPY_SOURCES = {
    "README.md": lambda: FILES["README.md"].read_text(encoding="utf-8"),
    "config/private.example.toml": lambda: FILES["config/private.example.toml"].read_text(encoding="utf-8"),
    "s2zbench/keys.py docstring": keys_docstring,
}


@pytest.mark.parametrize("name", list(FILES))
def test_every_keychain_add_command_is_the_documented_form(name: str) -> None:
    lines = add_lines(FILES[name].read_text(encoding="utf-8"))
    assert lines, f"{name} gives no `{ADD}` command"
    assert {line.strip(): form_problems(line) for line in lines if form_problems(line)} == {}


@pytest.mark.parametrize("name", list(COPY_SOURCES))
def test_every_keychain_command_names_the_item_with_the_same_placeholders(name: str) -> None:
    """[AD99] The add and delete commands (and README's find check) all write `-s <service> -a
    <account>`: one pair of names to fill in, whichever document the owner copies from."""
    text = prose(COPY_SOURCES[name]())
    assert {found.group("verb") for found in KEYCHAIN_COMMAND.finditer(text)} >= {"add", "delete"}, name
    assert naming_problems(text) == []


def test_the_keys_docstring_spells_both_commands_with_the_placeholders() -> None:
    doc = keys_docstring()
    assert "    " + DOCUMENTED_ADD in doc.splitlines()
    assert DOCUMENTED_DELETE in prose(doc)


@pytest.mark.parametrize("name", ["README.md", "config/private.example.toml"])
def test_the_texts_the_owner_fills_private_toml_from_tie_the_placeholders_to_its_keys(name: str) -> None:
    """[AD99] <service> and <account> are not the names of the private config's keys, so README.md and
    the template each say, in one sentence, that they are keychain_service and keychain_account."""
    sentences = re.split(r"(?<=[.!?])\s+", prose(FILES[name].read_text(encoding="utf-8")))
    words = (SERVICE, ACCOUNT, "keychain_service", "keychain_account")
    assert any(all(word in sentence for word in words) for sentence in sentences), words


# Items for the hint: the simulator's names, the template's own values, and names that need quoting.
HINT_ITEMS = [("s2zbench-sim", "sim-acct1"), ("s2zbench-runpod", "acct1"), ("my service", "it's")]


@pytest.mark.parametrize("service, account", HINT_ITEMS)
def test_the_hint_is_the_documented_add_command_with_the_items_values(service: str, account: str) -> None:
    """[AD99] keys.add_command, the hint the not-found message prints, is the documented add command
    with the item's own service and account, shell-quoted, where <service> and <account> stand: the same
    flags in the same order, -T "" present and -w last, so it can be pasted as it is."""
    hint = keys.add_command(service, account)
    assert hint == DOCUMENTED_ADD.replace(SERVICE, shlex.quote(service)).replace(ACCOUNT, shlex.quote(account))
    if (shlex.quote(service), shlex.quote(account)) == (service, account):
        assert form_problems(hint) == []


@pytest.mark.parametrize("exit_code, stdout", [(keys.SECURITY_NOT_FOUND_EXIT, ""), (0, "\n")],
                         ids=["no item", "empty item"])
def test_the_not_found_message_prints_the_hint_on_a_line_of_its_own(exit_code: int, stdout: str) -> None:
    """The message carries the hint as a whole line (nothing follows -w), the Allow advice and, as
    the docs do [AD137], the warning that a dialog you did not expect means another process asked."""
    def runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(cmd, exit_code, stdout=stdout, stderr="")

    with pytest.raises(keys.KeyMissing) as caught:
        keys.keychain_secret("s2zbench-sim", "sim-acct1", runner=runner)
    assert caught.value.reason == keys.REASON_NOT_FOUND
    message = str(caught.value)
    assert keys.add_command("s2zbench-sim", "sim-acct1") in [line.strip() for line in message.splitlines()]
    assert "click Allow, never Always Allow" in message
    assert "A dialog you did not expect means another process asked for the key." in message


@pytest.mark.parametrize("name", list(COPY_SOURCES))
def test_each_file_gives_the_keychain_advice(name: str) -> None:
    """Allow, never Always Allow; an unexpected dialog means another process asked; an existing item
    is deleted and added again (with the delete command spelled out, named with the placeholders)."""
    text = prose(COPY_SOURCES[name]())
    assert re.search(r'click "?Allow"?,? never "?Always Allow"?', text), "Allow / never Always Allow"
    assert re.search(r"another process asked", text), "an unexpected dialog means another process asked"
    assert DOCUMENTED_DELETE in text, "the delete command, named -s <service> -a <account>"
    assert re.search(r"add it again", text), "delete and add the item again"


@pytest.mark.parametrize("line, problem", [
    ("security add-generic-password -s <service> -a <account> -w", '-T ""'),
    ('security add-generic-password -s <service> -a <account> -w -T ""', "-w is not last"),
    ('security add-generic-password -s <service> -a <account> -T "" -w the-key', "text follows -w"),
    ('security add-generic-password -a <account> -s <service> -T "" -w', "not `security"),
])
def test_the_checker_refuses_the_forms_h1_rules_out(line: str, problem: str) -> None:
    """The doc test would catch a copy without -T "", with -w not last, with the key on the command
    line, or with the arguments reordered."""
    assert any(problem in p for p in form_problems(line)), form_problems(line)


@pytest.mark.parametrize("text", [
    'security add-generic-password -s <keychain_service> -a <keychain_account> -T "" -w',
    "(security delete-generic-password -s <keychain_service> -a <keychain_account>) and add it again.",
    'security add-generic-password -s s2zbench-runpod -a acct1 -T "" -w',
    "security find-generic-password -a <account> -s <service> -w",
    "security delete-generic-password -s <service> -a <account_name>",
    "security delete-generic-password -s <service> and add it again",
])
def test_the_naming_checker_refuses_other_names_values_and_orders(text: str) -> None:
    """[AD99] The template's former names, a real-looking item, swapped flags, a longer placeholder and
    a missing -a are each caught."""
    assert len(naming_problems(text)) == 1, naming_problems(text)


@pytest.mark.parametrize("text", [
    DOCUMENTED_ADD,
    f"(`{DOCUMENTED_DELETE}`) and add it again.",
    f"delete it with `{DOCUMENTED_DELETE}` and add it again",
    "security find-generic-password -s <service> -a <account> -w | sed 's/^/Authorization: Bearer /'",
])
def test_the_naming_checker_accepts_the_documented_naming(text: str) -> None:
    assert naming_problems(text) == []


def test_the_templates_former_spelling_is_refused() -> None:
    """[AD99] The final check's defect 3: with its commands written as before (<keychain_service>,
    <keychain_account>), the template fails, command by command; the old test let it pass."""
    text = FILES["config/private.example.toml"].read_text(encoding="utf-8")
    former = text.replace(f"-s {SERVICE} -a {ACCOUNT}", "-s <keychain_service> -a <keychain_account>")
    commands = list(KEYCHAIN_COMMAND.finditer(prose(former)))
    assert len(commands) >= 2 and len(naming_problems(prose(former))) == len(commands)
    assert [form_problems(line) for line in add_lines(former)] == [[]], "the form check alone lets it pass"
