"""Tests for the ``.claude/scripts/bash_repo_write_gate.py`` Claude Code PreToolUse hook.

The hook keeps Bash from changing repository files without the diff review
that the Edit/Write tools give the user. It lives outside any package, so it is
loaded from its file path. Most tests call :func:`decide` with an explicit,
fictitious repository root (``/fake/exaqc``) so they need no filesystem or git;
the git-root and worktree discovery and the stdin/stdout entry point are tested
against real temporary repositories.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

HOOK_PATH = (
    Path(__file__).resolve().parents[1]
    / ".claude"
    / "scripts"
    / "bash_repo_write_gate.py"
)
REPO = "/fake/exaqc"
ROOTS = {REPO}


def _load_hook() -> ModuleType:
    """Imports the hook script as a module.

    Returns:
        The loaded ``bash_repo_write_gate`` module.
    """
    spec = importlib.util.spec_from_file_location("bash_repo_write_gate", HOOK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hook = _load_hook()


def _decision(command: str, cwd: str = REPO) -> str | None:
    """Runs the hook's classifier against the fictitious repository.

    Args:
        command: The Bash command to classify.
        cwd: The command's working directory.

    Returns:
        ``"deny"``, ``"ask"``, or ``None`` when the command is allowed.
    """
    result = hook.decide(command, cwd=cwd, roots=ROOTS)
    return result[0] if result else None


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf outputs",
        "pytest -q; rm -rf artifacts 2>/dev/null; git status",
        "/bin/rm -f pyproject.toml",
        "rm -- -weird-name",
        "rmdir docs",
        "unlink README.md",
        "mv README.md README.old",
        "mv /tmp/scratch.txt notes.txt",
        "cp /tmp/x.py src/circuits/x.py",
        "cp -t src /tmp/x.py",
        "ln -s /tmp/x link",
        "truncate -s 0 README.md",
        "patch -p1 < /tmp/fix.diff",
        "rm *.log",
        "rm /fake/exaqc/CLAUDE.md",
        "sudo rm -rf build",
        "FOO=1 rm x",
        "env A=b rm x",
        "time rm x",
        "(cd src && rm x)",
        "bash -c 'rm -rf build'",
        'sh -c "mv a b"',
        "eval rm x",
        'echo "$(rm x)"',
        "echo `rm x`",
        "find . -name '*.orig' -delete",
        "find scripts -exec rm {} +",
        "ls | xargs rm",
        "ls | xargs -I{} rm {}",
        'rm "$TARGET"',
        "rm ${DIR}/x",
        "rm 'unterminated",
    ],
)
def test_denies_file_operations_inside_repo(command: str) -> None:
    """Denies file operations that change (or may change) files in the repository.

    Args:
        command: A command that deletes, moves, or overwrites a repository path,
            or whose targets cannot be verified.
    """
    assert _decision(command) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "git reset --hard origin/main",
        "git checkout -- README.md",
        "git switch other-branch",
        "git restore .",
        "git stash push -u -m tag",
        "git stash pop",
        "git clean -fdx",
        "git rm --cached x",
        "git pull",
        "git rebase main",
        "git merge --no-ff origin/main",
        "git -C /fake/exaqc/src reset --hard",
        "git -c core.pager=cat merge feature",
        "git --work-tree=/fake/exaqc checkout .",
        "git status && git reset --hard",
    ],
)
def test_denies_file_changing_git_inside_repo(command: str) -> None:
    """Denies git subcommands that change working-tree files when run on the repository.

    Args:
        command: A file-changing git command run inside the repository.
    """
    assert _decision(command) == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "rm -f /tmp/scratch.txt",
        "rm -rf /private/tmp/claude-501/session/scratchpad/out",
        "rm /tmp/*.log",
        "cp pyproject.toml /tmp/pyproject.toml",
        "cp -r src /private/tmp/copy",
        "truncate -s 0 /tmp/log.txt",
        "rm /tmp/x 2>/dev/null",
        "find /tmp/scratch -delete",
        "git status --short",
        "git diff",
        "git log --oneline -5",
        "git stash list",
        "git stash show -p",
        "git fetch origin",
        "ls -la outputs",
        "grep -rn 'rm -rf' scripts",
        'grep -n "git reset" CLAUDE.md',
        "pip install -e .",
        "python -m pytest -q tests",
        "black --check src tests",
        "black --diff scripts/rollout_on_ibm_hardware.py",
        "isort --check-only --diff src",
        "flake8 --max-line-length=200 src",
        "command -v rm",
        "echo done",
    ],
)
def test_allows_scratch_and_read_only_commands(command: str) -> None:
    """Lets scratch-space file operations and read-only commands through without a decision.

    Args:
        command: A command that changes nothing inside the repository.
    """
    assert _decision(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "rm ~/Downloads/old.zip",
        "rm -rf /fake/elsewhere/build",
        "cp README.md /fake/elsewhere/README.md",
        "git -C /fake/elsewhere reset --hard",
        "git commit -m 'message'",
        "black src tests",
        "python -m black scripts/rollout_on_ibm_hardware.py",
        "isort src",
    ],
)
def test_asks_for_outside_operations_commits_and_formatters(command: str) -> None:
    """Asks before file operations outside the repository, commits, and reformatting.

    Args:
        command: A command that changes files elsewhere, creates a commit, or
            rewrites files with a formatter.
    """
    assert _decision(command) == "ask"


def test_deny_wins_over_ask_in_compound_command() -> None:
    """Returns the strictest decision when a compound command mixes asks and denies."""
    assert _decision("rm ~/Downloads/x; rm README.md") == "deny"
    assert _decision("black src && git reset --hard") == "deny"


def test_repository_under_tmp_is_still_protected() -> None:
    """Treats a checkout under /tmp as the repository rather than scratch space."""
    # Roots are real paths (on macOS /tmp is a symlink to /private/tmp), as protected_roots() produces.
    root = os.path.realpath("/tmp/ci/exaqc")
    result = hook.decide("rm -rf src", cwd=root, roots={root})
    assert result is not None and result[0] == "deny"


def test_unknown_roots_fail_closed() -> None:
    """Denies non-scratch targets when no repository root could be determined."""
    assert hook.decide("rm -rf src", cwd="/fake/nowhere", roots=set())[0] == "deny"
    assert hook.decide("rm -rf /tmp/x", cwd="/fake/nowhere", roots=set()) is None


def test_scripted_edits_and_redirects_into_repo_are_denied() -> None:
    """Denies in-place edits and redirects into the repository, but not into scratch space."""
    assert _decision("sed -i 's/a/b/' README.md") == "deny"
    assert _decision("perl -i -pe 's/a/b/' README.md") == "deny"
    assert _decision("python - <<'EOF'\nprint(1)\nEOF") == "deny"
    assert _decision("python -c \"open('x', 'w').write('y')\"") == "deny"
    assert _decision("echo hi > README.md") == "deny"
    assert _decision("echo hi | tee notes.txt") == "deny"
    assert _decision("echo hi > /tmp/out.txt") is None
    assert _decision("awk '$1 > 2' data.csv") is None


def test_split_simple_commands_drops_redirections() -> None:
    """Splits on control operators and removes redirections, including glued fd numbers."""
    assert hook.split_simple_commands(
        "a 2>/dev/null && b > out.txt | c <in; (d) `e`"
    ) == [
        "a",
        "b",
        "c",
        "d",
        "e",
    ]
    assert hook.split_simple_commands("echo 'a; b' \"c | d\"") == [
        "echo 'a; b' \"c | d\""
    ]


def test_changed_paths_follows_operation_semantics() -> None:
    """Reports every operand for rm/mv, only the destination for cp, and the directory for patch."""
    assert hook.changed_paths("rm", ["-rf", "a", "b"]) == ["a", "b"]
    assert hook.changed_paths("mv", ["-f", "a", "b"]) == ["a", "b"]
    assert hook.changed_paths("cp", ["-r", "a", "b", "dest"]) == ["dest"]
    assert hook.changed_paths("cp", ["--target-directory=dest", "a"]) == ["dest"]
    assert hook.changed_paths("truncate", ["-s", "0", "f"]) == ["f"]
    assert hook.changed_paths("patch", ["-p1", "-d", "sub"]) == ["sub"]
    assert hook.changed_paths("patch", ["-p1"]) == ["."]


def _git(*args: str, cwd: Path) -> None:
    """Runs a git command for test setup, failing the test if it fails.

    Args:
        *args: The git arguments.
        cwd: The directory to run git in.
    """
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_protected_roots_include_main_checkout_from_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protects both a linked worktree and the main checkout that owns it.

    Args:
        tmp_path: Pytest's per-test temporary directory.
        monkeypatch: Used to point ``CLAUDE_PROJECT_DIR`` at the worktree.
    """
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=main)
    _git("worktree", "add", "-q", str(tmp_path / "wt"), cwd=main)
    worktree = tmp_path / "wt"
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(worktree))

    roots = hook.protected_roots(str(worktree))

    assert str(main.resolve()) in roots
    assert str(worktree.resolve()) in roots


def test_worktrees_outside_the_main_checkout_are_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protects a worktree outside the main checkout from a session in the main checkout.

    This is the layout of worktrees under ``~/Worktrees``: neither the
    session's project directory nor its working directory is inside them, so
    only listing the repository's worktrees finds them.

    Args:
        tmp_path: Pytest's per-test temporary directory.
        monkeypatch: Used to point ``CLAUDE_PROJECT_DIR`` at the main checkout.
    """
    main = tmp_path / "repo"
    main.mkdir()
    _git("init", "-q", cwd=main)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=main)
    elsewhere = tmp_path / "Worktrees" / "feature"
    elsewhere.parent.mkdir()
    _git("worktree", "add", "-q", str(elsewhere), cwd=main)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(main))

    roots = hook.protected_roots(str(main))

    assert str(elsewhere.resolve()) in roots
    assert (
        hook.decide(f"rm {elsewhere / 'README.md'}", cwd=str(main), roots=roots)[0]
        == "deny"
    )
    assert (
        hook.decide(f"git -C {elsewhere} merge main", cwd=str(main), roots=roots)[0]
        == "deny"
    )
    # A sibling that is not a worktree is not denied: it is asked about, or allowed through where
    # pytest's temporary directory is itself scratch space (under /tmp on Linux, but not on macOS).
    sibling = hook.decide(
        f"rm {tmp_path / 'Worktrees' / 'other.txt'}", cwd=str(main), roots=roots
    )
    assert sibling is None or sibling[0] == "ask"


def test_main_emits_deny_json_for_repo_rm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Runs the hook entry point end to end: a payload deleting a repo folder yields a JSON deny.

    Args:
        tmp_path: Pytest's per-test temporary directory, used as the repository.
        monkeypatch: Used to supply stdin and ``CLAUDE_PROJECT_DIR``.
        capsys: Captures the hook's stdout.
    """
    _git("init", "-q", cwd=tmp_path)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    payload = {
        "tool_input": {"command": "rm -rf outputs artifacts"},
        "cwd": str(tmp_path),
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))

    hook.main()

    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    assert "outputs" in output["permissionDecisionReason"]


def test_main_is_silent_for_allowed_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prints nothing (letting the command through) for an allowed command.

    Args:
        monkeypatch: Used to supply stdin.
        capsys: Captures the hook's stdout.
    """
    payload = {"tool_input": {"command": "git status"}, "cwd": "/tmp"}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))

    hook.main()

    assert capsys.readouterr().out == ""


def test_settings_wire_up_the_hook() -> None:
    """The tracked settings run this hook on Bash and ask before every file edit."""
    settings = json.loads((HOOK_PATH.parents[1] / "settings.json").read_text())
    assert "Edit(/**)" in settings["permissions"]["ask"]
    commands = [
        hook_entry["command"]
        for matcher in settings["hooks"]["PreToolUse"]
        if matcher["matcher"] == "Bash"
        for hook_entry in matcher["hooks"]
    ]
    assert any(
        ".claude/scripts/bash_repo_write_gate.py" in command for command in commands
    )
