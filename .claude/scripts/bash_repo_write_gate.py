#!/usr/bin/env python3
"""PreToolUse hook: stop Bash commands from modifying exaqc repo files unreviewed.

Every change to a repo file must be reviewed and approved by the user, which
the Edit/Write tools guarantee (their approval prompt shows the diff). Bash can
write files without that prompt, so this hook inspects each Bash command:

* scripted edits (``sed -i``, ``perl -i``, Python stdin/heredoc scripts,
  ``python -c`` that opens/writes files, redirects or ``tee`` into anything
  other than a temp/scratch path) are DENIED, with a reason telling Claude to
  use Edit/Write instead;
* file operations (``rm``/``rmdir``/``unlink``/``mv``/``cp``/``ln``/
  ``install``/``truncate``/``patch``, ``find -delete``, ``find -exec rm``, and
  ``xargs rm``) and file-changing ``git`` subcommands are DENIED when any path
  they change resolves inside the repository -- the main checkout or any of its
  worktrees -- or cannot be resolved (e.g. it uses ``$VAR``). They pass through
  untouched for scratch paths under ``/tmp``/``/private/tmp`` and still require
  the user's APPROVAL anywhere else outside the repo. ``git commit`` (which
  changes no working-tree files) also requires APPROVAL;
* formatters that rewrite files (``black``/``isort`` without ``--check`` or
  ``--diff``) require the user's APPROVAL, since the project asks before
  reformatting.

These are denials rather than approval prompts on purpose: an "ask" decision
can be resolved automatically (e.g. by Claude Code's auto mode) without the
user ever seeing it, whereas a "deny" cannot be approved from a prompt at all.
When such an operation is genuinely needed, Claude must ask in chat and the
user runs the command themselves.

Reads the hook payload as JSON on stdin and prints a PreToolUse decision as
JSON on stdout (nothing when the command is allowed through unchanged).

This file is tracked so the whole team inherits the gate; it is wired up by the
tracked ``.claude/settings.json``. It lives in ``.claude/scripts/`` rather than
``.claude/hooks/``, a folder that personal gitignore files often exclude.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys

#: Redirect/tee targets under these prefixes are scratch space, not the repo.
SAFE_TARGET_PREFIXES: tuple[str, ...] = ("/dev/", "/tmp/", "/private/tmp/")

#: Commands that edit files in place from a script -- use Edit/Write instead.
DENY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsed\b[^|;&]*\s-i", "sed -i"),
    (r"\bperl\b[^|;&]*\s-i", "perl -i"),
    (r"\bpython[0-9.]*\s+-\s*(<<|$|\|)", "a Python script read from stdin/heredoc"),
    (r"\|\s*python[0-9.]*\s+-?\s*($|[;&|])", "a Python script piped to python"),
    (
        r"\bpython[0-9.]*\s+-c\b.*(open\(|\.write|write_text|shutil|os\.(remove|rename|replace))",
        "python -c writing files",
    ),
)

#: Formatters that rewrite files unless run with ``--check``/``--diff`` -- ask first.
FORMATTER_ASK_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bblack\b(?![^|;&]*--(check|diff))", "black reformatting files"),
    (r"\bisort\b(?![^|;&]*--(check|diff))", "isort rewriting files"),
)

#: File operations whose every path argument may be changed (deleted, moved, truncated).
ALL_PATH_OPS: frozenset[str] = frozenset({"rm", "rmdir", "unlink", "mv", "truncate"})

#: File operations that only change their destination (the sources are just read).
DESTINATION_OPS: frozenset[str] = frozenset({"cp", "ln", "install"})

#: Every gated file operation (``patch`` changes files under its working directory).
FILE_OPS: frozenset[str] = ALL_PATH_OPS | DESTINATION_OPS | {"patch"}

#: Options of the gated file operations that consume the following token as a value.
VALUE_OPTIONS: dict[str, frozenset[str]] = {
    "truncate": frozenset({"-s", "-r", "--size", "--reference"}),
    "install": frozenset(
        {"-m", "-o", "-g", "--mode", "--owner", "--group", "-S", "--suffix"}
    ),
    "cp": frozenset({"-S", "--suffix"}),
    "mv": frozenset({"-S", "--suffix"}),
    "ln": frozenset({"-S", "--suffix"}),
    "patch": frozenset({"-p", "-i", "-o", "-r", "-B", "-z", "-F", "-D", "-V", "-Y"}),
}

#: Command prefixes that run the next word as the real command (with the options that take a value).
WRAPPERS: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-C", "-D", "-h", "-p", "-U"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "nohup": frozenset(),
    "time": frozenset(),
    "command": frozenset(),
    "builtin": frozenset(),
    "exec": frozenset({"-a"}),
    "xargs": frozenset(
        {"-I", "-i", "-n", "-P", "-L", "-l", "-d", "-E", "-e", "-s", "-a"}
    ),
}

#: Shells whose ``-c`` script is analyzed recursively.
SHELLS: frozenset[str] = frozenset({"bash", "sh", "zsh", "dash", "ksh"})

#: ``find`` actions that run a command on each match.
FIND_EXEC_ACTIONS: frozenset[str] = frozenset({"-exec", "-execdir", "-ok", "-okdir"})

#: Git subcommands that change working-tree files (or the index) -- denied inside the repo.
FILE_CHANGING_GIT: frozenset[str] = frozenset(
    {
        "checkout",
        "switch",
        "restore",
        "apply",
        "am",
        "reset",
        "stash",
        "clean",
        "rm",
        "mv",
        "merge",
        "rebase",
        "cherry-pick",
        "revert",
        "pull",
    }
)

#: Read-only ``git stash`` actions that stay allowed.
READ_ONLY_STASH: frozenset[str] = frozenset({"list", "show"})

#: Git global options that consume the following token as a value.
GIT_VALUE_OPTIONS: frozenset[str] = frozenset(
    {
        "-C",
        "-c",
        "--git-dir",
        "--work-tree",
        "--namespace",
        "--super-prefix",
        "--config-env",
    }
)

#: Cheap pre-filter: commands mentioning none of these skip the path analysis entirely.
HINT_PATTERN = re.compile(
    r"\b(rm|rmdir|unlink|mv|cp|ln|install|truncate|patch|git)\b|-delete\b"
)

#: Characters that make a path depend on shell expansion we cannot evaluate.
UNRESOLVABLE_CHARS: tuple[str, ...] = ("$", "`")

#: Characters that start a glob; a path is checked up to the first of these.
GLOB_CHARS: tuple[str, ...] = ("*", "?", "[", "{")

#: Decision severity, so the strictest decision across a compound command wins.
SEVERITY: dict[str, int] = {"ask": 1, "deny": 2}

DENY_HELP = (
    "This cannot be approved from a prompt. Use Edit/Write for content changes and the "
    "scratchpad (/tmp or /private/tmp) for scratch files; if this operation is genuinely "
    "needed, stop and ask the user in chat -- they can run the command themselves."
)


def _read_token(command: str, start: int) -> tuple[str, int]:
    """Reads one shell token (handling quotes) beginning at ``start``.

    Args:
        command: The Bash command string.
        start: Index at which the token begins.

    Returns:
        A tuple of the unquoted token text and the index just past it.
    """
    index = start
    length = len(command)
    chars: list[str] = []
    quote: str | None = None
    while index < length:
        char = command[index]
        if quote:
            if char == quote:
                quote = None
            else:
                chars.append(char)
        elif char in ("'", '"'):
            quote = char
        elif char in " \t;&|()<>":
            break
        else:
            chars.append(char)
        index += 1
    return "".join(chars), index


def redirect_targets(command: str) -> list[str]:
    """Finds the files a command redirects or tees output into.

    Scans with quote awareness so a ``>`` inside a quoted argument -- an awk
    program like ``'$1 > 2'`` or an SQL string -- is not mistaken for a file
    redirect. Captures the target of each ``>``/``>>`` redirect that appears
    outside quotes, plus ``tee`` arguments, with surrounding quotes stripped.
    File-descriptor duplications such as ``2>&1`` and ``>&2`` are skipped.

    Args:
        command: The Bash command string.

    Returns:
        The redirect/tee targets found outside quotes.
    """
    targets: list[str] = []
    index = 0
    length = len(command)
    quote: str | None = None
    while index < length:
        char = command[index]
        if quote:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            index += 1
            continue
        if char == ">":
            cursor = index + 1
            if cursor < length and command[cursor] == ">":  # '>>' append
                cursor += 1
            while cursor < length and command[cursor] in " \t":
                cursor += 1
            if cursor < length and command[cursor] == "&":  # '>&' fd duplication
                index = cursor + 1
                continue
            target, index = _read_token(command, cursor)
            if target:
                targets.append(target)
            continue
        index += 1

    for match in re.finditer(r"\btee\s+((?:-\S+\s+)*)([^\s;&|)]+)", command):
        targets.append(match.group(2).strip("'\""))
    return targets


def split_simple_commands(command: str) -> list[str]:
    """Splits a shell command line into its simple commands, with redirections removed.

    Scans with quote awareness and breaks on the unquoted control operators
    ``;``, ``&``, ``|``, newlines, parentheses, and backticks, so chained,
    piped, backgrounded, sub-shelled, and substituted commands are each returned
    separately. Redirections (``>file``, ``2>/dev/null``, ``<in``, ``>&2``) are
    dropped from each command, including a file-descriptor number written
    directly before the operator; redirect targets are checked separately by
    :func:`redirect_targets`. Quotes are preserved for :func:`shlex.split`.

    Args:
        command: The Bash command string.

    Returns:
        The non-empty simple commands, in order.
    """
    segments: list[str] = []
    current: list[str] = []
    index = 0
    length = len(command)
    quote: str | None = None
    while index < length:
        char = command[index]
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            elif char == "\\" and quote == '"' and index + 1 < length:
                current.append(command[index + 1])
                index += 1
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            current.append(char)
        elif char == "\\" and index + 1 < length:
            current.append(char)
            current.append(command[index + 1])
            index += 1
        elif char in ";&|\n()`":
            segments.append("".join(current))
            current = []
        elif char in "<>":
            # Drop a file-descriptor number glued to the operator (the '2' in '2>/dev/null').
            digits = 0
            while digits < len(current) and current[-1 - digits].isdigit():
                digits += 1
            if digits and (digits == len(current) or current[-1 - digits] in " \t"):
                del current[-digits:]
            cursor = index + 1
            while cursor < length and command[cursor] in "<>&":
                cursor += 1
            while cursor < length and command[cursor] in " \t":
                cursor += 1
            _, index = _read_token(command, cursor)
            continue
        else:
            current.append(char)
        index += 1
    segments.append("".join(current))
    return [segment.strip() for segment in segments if segment.strip()]


def _git_toplevels(directory: str) -> set[str]:
    """Returns the repository roots that contain ``directory``, according to git.

    Includes the working tree's top level and, when the directory belongs to a
    linked worktree, the main checkout that owns it (the parent of the shared
    ``.git`` directory), so a worktree session also protects the main checkout.

    Args:
        directory: An existing directory to ask git about.

    Returns:
        The real paths of the containing roots; empty when the directory is not
        inside a git repository or git is unavailable.
    """
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                directory,
                "rev-parse",
                "--show-toplevel",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) < 2:
        return set()
    roots = {os.path.realpath(lines[0])}
    # --git-common-dir may be relative to the directory git was run in.
    common_dir = os.path.realpath(os.path.join(directory, lines[1]))
    if os.path.basename(common_dir) == ".git":
        roots.add(os.path.dirname(common_dir))
    return roots


def _git_worktrees(directory: str) -> set[str]:
    """Returns every working tree of the repository that contains ``directory``.

    Lists the main checkout and all linked worktrees (``git worktree list
    --porcelain``), wherever they live on disk. Worktrees created outside the
    main checkout (e.g. under ``~/Worktrees``) are otherwise unknown to a
    session whose project and working directory are the main checkout, so a
    command could change their files without the gate noticing.

    Args:
        directory: An existing directory to ask git about.

    Returns:
        The real paths of the working trees; empty when the directory is not
        inside a git repository or git is unavailable.
    """
    try:
        result = subprocess.run(
            ["git", "-C", directory, "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if result.returncode != 0:
        return set()
    prefix = "worktree "
    return {
        os.path.realpath(line[len(prefix) :])
        for line in result.stdout.splitlines()
        if line.startswith(prefix)
    }


def protected_roots(cwd: str) -> set[str]:
    """Collects the directories whose contents the hook protects.

    Combines ``$CLAUDE_PROJECT_DIR`` (set by Claude Code for the session's
    project) with the git roots -- worktree and main checkout -- containing
    either it or the command's working directory, and every other worktree of
    those repositories, wherever it lives on disk.

    Args:
        cwd: The Bash command's working directory.

    Returns:
        The real paths of the protected roots (possibly empty when neither the
        project directory nor the working directory is known to git).
    """
    roots: set[str] = set()
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR", "")
    if project_dir:
        roots.add(os.path.realpath(project_dir))
    for directory in (cwd, project_dir):
        if directory and os.path.isdir(directory):
            roots |= _git_toplevels(directory)
            roots |= _git_worktrees(directory)
    return roots


def resolve_path(path: str, cwd: str) -> str | None:
    """Resolves a command-line path argument to an absolute real path.

    Expands ``~``, makes relative paths absolute against ``cwd``, and follows
    symlinks (so ``/tmp`` becomes ``/private/tmp`` on macOS). A glob is resolved
    to the directory holding its first wildcard, since every match lives there.

    Args:
        path: The path as written on the command line (already unquoted).
        cwd: The directory relative paths are resolved against.

    Returns:
        The resolved real path, or ``None`` when the path depends on shell
        expansion (``$VAR``, command substitution) that cannot be evaluated.
    """
    if any(char in path for char in UNRESOLVABLE_CHARS):
        return None
    wildcard = min(
        (path.index(char) for char in GLOB_CHARS if char in path), default=-1
    )
    if wildcard >= 0:
        prefix = path[:wildcard]
        path = prefix if prefix.endswith("/") else os.path.dirname(prefix)
    path = os.path.expanduser(path) or "."
    if not os.path.isabs(path):
        path = os.path.join(cwd, path)
    return os.path.realpath(path)


def _is_scratch(path: str) -> bool:
    """Reports whether a resolved path is in scratch space (``/tmp``, ``/private/tmp``, ``/dev``).

    Args:
        path: An absolute, resolved path.

    Returns:
        True when the path lies under one of :data:`SAFE_TARGET_PREFIXES`.
    """
    return (path + "/").startswith(SAFE_TARGET_PREFIXES)


def classify_paths(
    label: str, paths: list[str], cwd: str, roots: set[str]
) -> tuple[str, str] | None:
    """Decides whether an operation that changes ``paths`` is allowed.

    Args:
        label: A short description of the operation for the decision reason.
        paths: The path arguments the operation changes, as written.
        cwd: The directory relative paths are resolved against.
        roots: The protected repository roots; when empty, every path outside
            scratch space is treated as inside the repository (fail closed).

    Returns:
        ``("deny", reason)`` if any path is inside a protected root (checked
        before scratch space, so a checkout under ``/tmp`` stays protected) or
        cannot be resolved, ``("ask", reason)`` if any path is elsewhere outside
        scratch space, or ``None`` when every path is scratch space.
    """
    outside: list[str] = []
    for raw in paths:
        resolved = resolve_path(raw, cwd)
        if resolved is None:
            return (
                "deny",
                f"Blocked {label}: the path {raw!r} depends on shell expansion, so it cannot be "
                f"verified to be outside the exaqc repository. {DENY_HELP}",
            )
        # The repository check comes first so a checkout that itself lives under /tmp stays protected.
        if roots:
            inside = any(
                resolved == root or resolved.startswith(root + os.sep) for root in roots
            )
        else:
            inside = not _is_scratch(resolved)
        if not inside and _is_scratch(resolved):
            continue
        if inside:
            return (
                "deny",
                f"Blocked {label} on {raw!r}: it would change files inside the exaqc repository "
                f"without a diff review. {DENY_HELP}",
            )
        outside.append(raw)
    if outside:
        return (
            "ask",
            f"This Bash command runs {label} on {', '.join(outside)} (outside the repository). "
            "Approve only if intended.",
        )
    return None


def _operands(op: str, args: list[str]) -> tuple[list[str], str | None]:
    """Separates a file operation's arguments into operands and its target directory.

    Skips options (and the values of options listed in :data:`VALUE_OPTIONS`);
    everything after ``--`` is an operand.

    Args:
        op: The file operation's command name.
        args: The tokens following the command name.

    Returns:
        A tuple of the operands and the ``-t``/``--target-directory`` (or, for
        ``patch``, ``-d``/``--directory``) value, if one was given.
    """
    operands: list[str] = []
    directory: str | None = None
    value_options = VALUE_OPTIONS.get(op, frozenset())
    directory_options = (
        {"-d", "--directory"} if op == "patch" else {"-t", "--target-directory"}
    )
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            operands.extend(args[index + 1 :])
            break
        name, _, value = arg.partition("=")
        if name in directory_options:
            directory = (
                value if value else (args[index + 1] if index + 1 < len(args) else None)
            )
            index += 1 if value else 2
            continue
        if arg.startswith("-") and arg != "-":
            index += 2 if name in value_options and not value else 1
            continue
        operands.append(arg)
        index += 1
    return operands, directory


def changed_paths(op: str, args: list[str]) -> list[str]:
    """Returns the paths a gated file operation changes.

    ``rm``/``rmdir``/``unlink``/``mv``/``truncate`` change every operand;
    ``cp``/``ln``/``install`` change only their destination (the
    ``-t`` directory or the last operand; every operand for ``install -d``);
    ``patch`` changes files under its ``-d`` directory or working directory.

    Args:
        op: The file operation's command name.
        args: The tokens following the command name.

    Returns:
        The changed paths as written; ``"."`` stands for the working directory.
    """
    operands, directory = _operands(op, args)
    if op == "patch":
        return [directory or "."]
    if op in DESTINATION_OPS:
        if directory is not None:
            return [directory]
        if op == "install" and "-d" in args:
            return operands
        return operands[-1:] if operands else []
    return operands


def _strip_prefixes(tokens: list[str]) -> tuple[list[str], bool]:
    """Removes leading variable assignments and wrapper commands (``sudo``, ``env``, ``xargs``, ...).

    Args:
        tokens: The tokens of one simple command.

    Returns:
        A tuple of the remaining tokens (starting at the real command) and
        whether an ``xargs`` wrapper was seen, meaning the real command's
        arguments also come from standard input.
    """
    from_stdin = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", token):
            index += 1
            continue
        name = os.path.basename(token)
        if name not in WRAPPERS:
            break
        from_stdin = from_stdin or name == "xargs"
        index += 1
        while index < len(tokens) and (
            tokens[index].startswith("-") or (name == "env" and "=" in tokens[index])
        ):
            index += 2 if tokens[index] in WRAPPERS[name] else 1
    return tokens[index:], from_stdin


def _classify_git(args: list[str], cwd: str, roots: set[str]) -> tuple[str, str] | None:
    """Decides whether a ``git`` invocation may run.

    Args:
        args: The tokens following ``git``.
        cwd: The directory the command runs in (``-C`` is applied on top of it).
        roots: The protected repository roots.

    Returns:
        ``("deny", reason)`` for a file-changing subcommand run on the
        repository, ``("ask", reason)`` for one run on another repository or
        for ``git commit``, otherwise ``None``.
    """
    directory = cwd
    index = 0
    while index < len(args) and args[index].startswith("-"):
        name, _, value = args[index].partition("=")
        if name in ("-C", "--work-tree"):
            target = value or (args[index + 1] if index + 1 < len(args) else "")
            resolved = resolve_path(target, directory)
            directory = resolved if resolved is not None else target
        index += 2 if name in GIT_VALUE_OPTIONS and not value else 1
    if index >= len(args):
        return None
    subcommand = args[index]
    if subcommand == "commit":
        return (
            "ask",
            "This Bash command creates a git commit. Approve only if the user asked for it.",
        )
    if subcommand not in FILE_CHANGING_GIT:
        return None
    rest = args[index + 1 :]
    if subcommand == "stash" and rest and rest[0] in READ_ONLY_STASH:
        return None
    return classify_paths(
        f"the file-changing command 'git {subcommand}'", [directory], cwd, roots
    )


def classify_simple_command(
    tokens: list[str], cwd: str, roots: set[str]
) -> list[tuple[str, str]]:
    """Classifies one simple command (already tokenized) for gated file operations.

    Recurses into ``bash -c``/``sh -c`` scripts, ``eval`` arguments, and
    command substitutions embedded in arguments; checks ``find -delete`` and
    ``find -exec rm`` against the search roots; denies gated operations fed by
    ``xargs`` (their targets come from standard input and cannot be checked).

    Args:
        tokens: The tokens of one simple command.
        cwd: The directory the command runs in.
        roots: The protected repository roots.

    Returns:
        Every non-allow decision found, as ``(decision, reason)`` tuples.
    """
    decisions: list[tuple[str, str]] = []
    for token in tokens:
        if "$(" in token or "`" in token:
            decisions.extend(classify_command(token.replace("$(", "("), cwd, roots))

    tokens, from_stdin = _strip_prefixes(tokens)
    if not tokens:
        return decisions
    name, args = os.path.basename(tokens[0]), tokens[1:]

    if name in SHELLS and "-c" in args and args.index("-c") + 1 < len(args):
        decisions.extend(classify_command(args[args.index("-c") + 1], cwd, roots))
    elif name == "eval":
        decisions.extend(classify_command(" ".join(args), cwd, roots))
    elif name == "git":
        decision = _classify_git(args, cwd, roots)
        if decision:
            decisions.append(decision)
    elif name == "find":
        starts = []
        for arg in args:
            if arg.startswith(("-", "(", "!")):
                break
            starts.append(arg)
        executes_op = any(
            arg in FIND_EXEC_ACTIONS
            and i + 1 < len(args)
            and os.path.basename(args[i + 1]) in FILE_OPS
            for i, arg in enumerate(args)
        )
        if "-delete" in args or executes_op:
            decision = classify_paths(
                "a find that deletes or changes files", starts or ["."], cwd, roots
            )
            if decision:
                decisions.append(decision)
    elif name in FILE_OPS:
        if from_stdin:
            decisions.append(
                (
                    "deny",
                    f"Blocked xargs {name}: its targets come from standard input, so they cannot be "
                    f"verified to be outside the exaqc repository. {DENY_HELP}",
                )
            )
        else:
            decision = classify_paths(
                f"a file {name}", changed_paths(name, args), cwd, roots
            )
            if decision:
                decisions.append(decision)
    return decisions


def classify_command(command: str, cwd: str, roots: set[str]) -> list[tuple[str, str]]:
    """Classifies every simple command in a command line for gated file operations.

    Args:
        command: The Bash command string (or a nested script).
        cwd: The directory the command runs in.
        roots: The protected repository roots.

    Returns:
        Every non-allow decision found, as ``(decision, reason)`` tuples. A
        command whose quoting cannot be parsed is denied (fail closed).
    """
    decisions: list[tuple[str, str]] = []
    for segment in split_simple_commands(command):
        try:
            tokens = shlex.split(segment)
        except ValueError:
            decisions.append(
                (
                    "deny",
                    f"Blocked a command that could not be parsed ({segment!r}), so its file operations "
                    f"cannot be verified. {DENY_HELP}",
                )
            )
            continue
        decisions.extend(classify_simple_command(tokens, cwd, roots))
    return decisions


def decide(
    command: str, cwd: str | None = None, roots: set[str] | None = None
) -> tuple[str, str] | None:
    """Classifies a Bash command as allowed, needing approval, or denied.

    Args:
        command: The Bash command string.
        cwd: The command's working directory; defaults to the hook's own.
        roots: The protected repository roots; computed with
            :func:`protected_roots` when omitted (tests pass them explicitly).

    Returns:
        ``None`` to let the command through, or ``(decision, reason)`` where
        ``decision`` is ``"deny"`` or ``"ask"`` -- the strictest decision found
        anywhere in the command.
    """
    for pattern, label in DENY_PATTERNS:
        if re.search(pattern, command, flags=re.MULTILINE):
            return (
                "deny",
                f"Blocked {label}: exaqc repo files may only be changed with the "
                "Edit/Write tools so the user reviews and approves every diff. "
                "Use Edit/Write (or write the script's output to the scratchpad).",
            )

    # Targets beginning with '$' use an unexpanded variable we cannot resolve
    # (commonly a temp/scratchpad path); don't flag what we can't evaluate.
    unsafe = [
        t
        for t in redirect_targets(command)
        if not t.startswith(SAFE_TARGET_PREFIXES) and not t.startswith("$")
    ]
    if unsafe:
        return (
            "deny",
            f"Blocked shell redirect/tee into {', '.join(unsafe)}: exaqc repo files may "
            "only be changed with the Edit/Write tools so the user reviews every diff. "
            "Write scratch output under /tmp or /private/tmp (the scratchpad) instead.",
        )

    decisions: list[tuple[str, str]] = [
        (
            "ask",
            f"This Bash command looks like {label}, which may change exaqc files "
            "without a diff review. Approve only if intended.",
        )
        for pattern, label in FORMATTER_ASK_PATTERNS
        if re.search(pattern, command, flags=re.MULTILINE)
    ]
    if HINT_PATTERN.search(command):
        cwd = cwd or os.getcwd()
        if roots is None:
            roots = protected_roots(cwd)
        decisions.extend(classify_command(command, cwd, roots))
    if not decisions:
        return None
    return max(decisions, key=lambda decision: SEVERITY[decision[0]])


def main() -> None:
    """Reads the hook payload and prints the PreToolUse decision, if any.

    Returns:
        None. Writes a JSON decision to stdout when the command is gated.
    """
    payload = json.load(sys.stdin)
    command = str(payload.get("tool_input", {}).get("command", ""))
    cwd = payload.get("cwd") or None
    decision = decide(command, cwd=str(cwd) if cwd else None)
    if decision is None:
        return
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": decision[0],
                    "permissionDecisionReason": decision[1],
                }
            }
        )
    )


if __name__ == "__main__":
    main()
