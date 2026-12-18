"""API keys come only from the macOS Keychain, and never while production credentials are loaded.

Rules:
- Keys are never read from environment variables, files or command-line arguments.
- The driver refuses to start if the shell looks like it sourced the operator's production
  credential file, so a benchmark process can never hold production deploy credentials.
- Key values are never logged; use `redact()` on anything that might contain one.

The owner adds a key once, typed at a hidden prompt (it never appears in shell history) [H1]:

    security add-generic-password -s <service> -a <account> -T "" -w

`-T ""` gives the item an empty access list, so no application can read it without the Keychain
dialog, and `-w` comes last so that `security` prompts for the value instead of taking it from the
command line. When the dialog appears for a bench command, click "Allow", never "Always Allow":
"Always Allow" would let /usr/bin/security hand the key to any later process of the owner without
asking. A dialog that appears when no bench command is running means another process asked for the
key. An item added earlier without `-T ""` keeps its old access list: delete it
(`security delete-generic-password -s <service> -a <account>`) and add it again with the command
above. Keyed commands need the owner's GUI login session, because the dialog can only appear there.

Standard library only: this module runs in the key-holding process (ARCHITECTURE principle 5).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from typing import Mapping

# /usr/bin/security exits with this code when no item matches (errSecItemNotFound).
SECURITY_NOT_FOUND_EXIT = 44

# KeyMissing.reason values [H1]: the item does not exist (or holds nothing), or the Keychain
# refused to hand it over (the dialog was cancelled or denied, or no GUI session could show it).
REASON_NOT_FOUND = "not_found"
REASON_DENIED = "denied"

# Variable names the operator credential file is known to export, plus generic patterns.
KNOWN_OPERATOR_VARS = frozenset(
    {
        "WRITE_CAPABLE_API_KEY",
        "READ_ONLY_RUNPOD_API_KEY",
        "RUNPOD_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
        "INTERNAL_API_SECRET",
        "BFL_API_KEY",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "DOCKER_TOKEN",
        "DOCKERHUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    }
)
_PATTERN = re.compile(
    r"(RUNPOD|CLOUDFLARE|WRANGLER|R2_|BFL|DOCKER|FIREBASE|TURNSTILE|CRON|HMAC).*(KEY|TOKEN|SECRET|PASSWORD)",
    re.IGNORECASE,
)


class UnsafeEnvironment(RuntimeError):
    pass


class KeyMissing(RuntimeError):
    """No usable key came from the Keychain.

    `reason` tells the driver what the owner has to do [H1]: "not_found" (add the item, or delete
    and re-add an empty one) or "denied" (the Keychain refused, or the dialog was cancelled; keyed
    commands need the GUI login session). The message never contains a key.
    """

    def __init__(self, message: str, reason: str = REASON_NOT_FOUND) -> None:
        super().__init__(message)
        self.reason = reason


def add_command(service: str, account: str) -> str:
    """The documented command that adds the item, with -T "" and -w last [H1].

    Service and account are shell-quoted, so the line can be pasted as it is.
    """
    return f'security add-generic-password -s {shlex.quote(service)} -a {shlex.quote(account)} -T "" -w'


def operator_credentials_present(environ: Mapping[str, str] | None = None) -> list[str]:
    """Names (never values) of environment variables that look like production credentials."""
    env = os.environ if environ is None else environ
    hits = []
    for name, value in env.items():
        if not value:
            continue
        if name in KNOWN_OPERATOR_VARS or _PATTERN.search(name):
            hits.append(name)
    return sorted(hits)


def assert_clean_environment(environ: Mapping[str, str] | None = None) -> None:
    hits = operator_credentials_present(environ)
    if hits:
        raise UnsafeEnvironment(
            "Refusing to run: this shell holds credential-like variables ("
            + ", ".join(hits)
            + "). Open a fresh terminal that has not sourced the operator env file, then retry."
        )


def _not_found_message(service: str, account: str, what: str) -> str:
    return (
        f"{what} for service '{service}', account '{account}'. Add it at a hidden prompt with:\n"
        f"  {add_command(service, account)}\n"
        "When a bench command asks, click Allow, never Always Allow. A dialog you did not expect means "
        "another process asked for the key. An item that exists but holds no key must be deleted and "
        "added again with the command above."
    )


def keychain_secret(service: str, account: str, runner=subprocess.run) -> str:
    """Read one generic password from the login Keychain via /usr/bin/security.

    Exit 44 means no such item ("not_found": the message gives the add command); any other
    failure means the Keychain refused to hand the key over ("denied": the dialog was cancelled or
    denied, or no GUI login session could show it). The output is never put into a message.
    """
    if not service or not account:
        raise ValueError("service and account are required")
    proc = runner(
        ["/usr/bin/security", "find-generic-password", "-s", service, "-a", account, "-w"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == SECURITY_NOT_FOUND_EXIT:
        raise KeyMissing(_not_found_message(service, account, "No Keychain item"), REASON_NOT_FOUND)
    if proc.returncode != 0:
        raise KeyMissing(
            f"The Keychain refused the item for service '{service}', account '{account}', or its dialog was "
            "cancelled or denied. Keyed commands need the GUI login session (the dialog cannot appear over "
            "ssh or in a background session): run the command again from a terminal in that session, and "
            "click Allow, never Always Allow. A dialog you did not expect means another process asked.",
            REASON_DENIED,
        )
    value = proc.stdout.rstrip("\n")
    if not value:
        raise KeyMissing(_not_found_message(service, account, "The Keychain item is empty"), REASON_NOT_FOUND)
    return value


def redact(text: str, secrets: list[str]) -> str:
    """Replace every occurrence of each secret (and Bearer tokens) in text."""
    out = text
    for s in secrets:
        if s:
            out = out.replace(s, "<redacted>")
    return re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1<redacted>", out)
