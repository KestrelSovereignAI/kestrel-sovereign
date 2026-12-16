"""Tests for the path & binary policy resolvers (#835)."""

from pathlib import Path

import itertools
import shlex
import shutil
import string
import subprocess
import tempfile

import pytest

from kestrel_sovereign.features.computer_use.policy import (
    BinaryPolicy,
    Decision,
    PathPolicy,
    command_contains_unquoted_shell_control,
    command_word_is_shell_grammar,
    first_shell_significant_character,
    first_unquoted_shell_control,
    quote_words_containing_shell_syntax,
    split_command,
)


def test_path_policy_deny_wins():
    pol = PathPolicy(allow=["/home/me"], deny=["/home/me/.ssh"])
    result = pol.evaluate(Path("/home/me/.ssh/id_rsa"), write=False)
    assert result.decision is Decision.DENY


def test_path_policy_allow_read_auto_approve():
    pol = PathPolicy(allow=["/home/me"], deny=[], auto_approve_read=True)
    result = pol.evaluate(Path("/home/me/foo.txt"), write=False)
    assert result.decision is Decision.ALLOW


def test_path_policy_allow_write_requires_approval():
    pol = PathPolicy(allow=["/home/me"], deny=[])
    result = pol.evaluate(Path("/home/me/foo.txt"), write=True)
    assert result.decision is Decision.REQUIRE_APPROVAL


def test_path_policy_no_match_requires_approval():
    pol = PathPolicy(allow=["/home/me"], deny=[])
    result = pol.evaluate(Path("/var/log/syslog"), write=False)
    assert result.decision is Decision.REQUIRE_APPROVAL


def test_path_policy_auto_approve_off():
    pol = PathPolicy(allow=["/home/me"], deny=[], auto_approve_read=False)
    result = pol.evaluate(Path("/home/me/foo.txt"), write=False)
    assert result.decision is Decision.REQUIRE_APPROVAL


def test_binary_policy_denied():
    pol = BinaryPolicy(allow=["git"], deny=["rm"])
    assert pol.evaluate(["rm", "-rf", "/"]).decision is Decision.DENY


def test_binary_policy_allow_listed_short_circuits_to_allow():
    # #1694: allow-listed binaries are pre-approved (Decision.ALLOW)
    # so the queue is bypassed, matching auto_approve_read for paths.
    pol = BinaryPolicy(allow=["git"], deny=[])
    result = pol.evaluate(["git", "status"])
    assert result.decision is Decision.ALLOW
    assert result.rule == "allow:git"


def test_binary_policy_unknown_requires_approval():
    # #1694: no_match no longer hard-denies; it routes through the
    # ApprovalQueue so the operator can vouch for an unusual binary.
    pol = BinaryPolicy(allow=["git"], deny=[])
    result = pol.evaluate(["touch", "/tmp/x"])
    assert result.decision is Decision.REQUIRE_APPROVAL
    assert result.rule == "no_match:touch"


def test_binary_policy_deny_wins_over_allow():
    # An entry on both lists must still hard-deny (deny-wins).
    pol = BinaryPolicy(allow=["sudo"], deny=["sudo"])
    assert pol.evaluate(["sudo", "-i"]).decision is Decision.DENY


def test_binary_policy_basename_match():
    pol = BinaryPolicy(allow=["git"], deny=[])
    assert pol.evaluate(["/usr/bin/git", "status"]).decision is Decision.ALLOW


def test_binary_policy_string_input():
    pol = BinaryPolicy(allow=["git"], deny=[])
    assert pol.evaluate("git status").decision is Decision.ALLOW


def test_binary_policy_empty_argv():
    pol = BinaryPolicy(allow=["git"], deny=[])
    assert pol.evaluate([]).decision is Decision.DENY


def test_split_command():
    assert split_command("git commit -m 'hello world'") == ["git", "commit", "-m", "hello world"]
    assert split_command(["already", "split"]) == ["already", "split"]


# ---------------------------------------------------------------------------
# Compound-command guard (#1694 codex review P1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "echo hi",
        "ls -la /tmp",
        "git status",
        # Quoted control chars are inert.
        'echo "; rm -rf /"',
        "echo '; rm -rf /'",
        # Quoted dollar sign inside single quotes is inert.
        "echo 'cost $5'",
        # Single hyphen in arg name is fine.
        "rg -i pattern",
        # An escaped control character composes nothing: bash reads
        # `\;` as a literal semicolon, so there is no second command
        # for the guard to warn about.
        r"echo a\; b",
    ],
)
def test_compound_guard_clean_commands(cmd):
    assert command_contains_unquoted_shell_control(cmd) is False


@pytest.mark.parametrize(
    "cmd,trigger",
    [
        ("git status; rm -rf /tmp/x", ";"),
        ("git status && rm -rf /tmp/x", "&"),
        ("git status || true", "|"),
        ("ls | grep secret", "|"),
        ("echo `whoami`", "backtick"),
        ("echo $(whoami)", "$ + ("),
        ("ls > /etc/foo", ">"),
        ("cat < /etc/passwd", "<"),
        ("git status\nrm -rf /tmp/x", "newline"),
        # codex review round 6: an ESCAPED quote is a literal to bash,
        # so the separator after it is live. Reading it as opening a
        # quoted region hid the `;` and auto-approved the line on the
        # codex bridge, where a real shell then ran `sudo`.
        (r"echo foo\'; sudo -n true", "escaped single quote"),
        (r'echo foo\"; sudo -n true', "escaped double quote"),
        # Double-quoted but with a $ inside — still active (variable
        # expansion is enabled in "..."), so we treat $ as risky.
        ('echo "$HOME"', "$"),
    ],
)
def test_compound_guard_flags_unquoted_metacharacters(cmd, trigger):
    assert command_contains_unquoted_shell_control(cmd) is True, (
        f"expected {trigger!r} to flag: {cmd!r}"
    )


@pytest.mark.parametrize(
    "cmd,expected",
    [
        ("ls | grep secret", (3, "|")),
        ("git status; rm -rf /tmp/x", (10, ";")),
        # The FIRST one, not any one: an inert quoted ``;`` sits before
        # the live ``|``, and reporting the quoted one would name a
        # character the caller is allowed to keep.
        ("""echo '; x' | wc -l""", (11, "|")),
        ('echo "$HOME"', (6, "$")),
        ("echo hi", None),
    ],
)
def test_first_unquoted_shell_control_reports_where_and_which(cmd, expected):
    """#3129 needs the character, not just its existence.

    ``ComputerUseFeature.shell`` refuses a command it cannot honour and
    has to say which character it could not honour — a caller told only
    "no" cannot tell which part of what they wrote was the problem.
    """
    assert first_unquoted_shell_control(cmd) == expected


@pytest.mark.parametrize(
    "cmd",
    [
        "echo hi",
        'echo "; rm -rf /"',
        "ls | grep secret",
        "git status && rm -rf /tmp/x",
        "echo `whoami`",
        None,
        ["ls", "-la"],
    ],
)
def test_the_boolean_guard_is_exactly_the_scanner(cmd):
    """The compound-command guard is now a wrapper over the scanner.

    #1694's downgrade and #3129's refusal must never disagree about
    what counts as a shell control character: two answers to one
    question is how a command gets refused on one path and queued on
    another.
    """
    assert command_contains_unquoted_shell_control(cmd) is (
        first_unquoted_shell_control(cmd) is not None
    )


@pytest.mark.parametrize(
    "cmd",
    [
        "echo hi",
        "git diff -U2 -- kestrel_sovereign/policy.py",
        "ls -la /tmp",
        "python -m pytest -q",
        "grep -E 'a|b' file.txt",
        'echo "plain text"',
        "curl -sS https://example.com/a,b+c@d",
        "echo 'anything at all: | ; $x `y` *'",
    ],
)
def test_an_inert_command_runs(cmd):
    """The allow-list has to leave ordinary commands alone.

    A sound rule that refused everything would also never run a command
    whose argv differed, so this half is what makes the other half mean
    something.
    """
    assert first_shell_significant_character(cmd) is None


@pytest.mark.parametrize(
    "cmd,char",
    [
        # Composition and redirection.
        ("cat a.txt | tr a-z A-Z", "|"),
        ("echo hi; true", ";"),
        ("ls > /tmp/x", ">"),
        ("echo a && b", "&"),
        # Expansion, in all the spellings five review rounds turned up.
        ("echo $HOME", "$"),
        ('echo "$HOME"', "$"),
        ("echo `whoami`", "`"),
        ("echo $[1+1]", "$"),
        ('echo $"hello"', "$"),
        ("ls *.py", "*"),
        ("echo {a,b}", "{"),
        ("echo {a{b}c,d}", "{"),
        ("echo ~", "~"),
        ("echo HOME=~", "~"),
        ("echo hi # note", "#"),
        (r'echo "a\$HOME"', "\\"),
        # Word structure the tokenizer and the shell disagree about.
        ("echo a\nb", "\n"),
        ("echo hi\r", "\r"),
        ("echo a\\\nb", "\\"),
    ],
)
def test_a_shell_significant_character_is_refused(cmd, char):
    """Each of these ran and reported success with a different argv.

    The list is the accumulated output of five review rounds. Under the
    deny-list it took five rounds to cover them; under the allow-list
    every one falls out of the same rule, and so does the next spelling
    nobody has thought of.
    """
    found = first_shell_significant_character(cmd)
    assert found is not None, cmd
    assert found.char == char, (cmd, found)


@pytest.mark.parametrize(
    "cmd",
    [
        "echo price$",
        "rg foo$ file",
        'echo "$"',
        "echo a[b",
        "echo {a}",
        "echo --foo=~",
        'echo ""#x',
    ],
)
def test_the_rule_is_sound_rather_than_exact(cmd):
    """These reach the program identically either way, and are refused.

    Stated as a test rather than hidden in a docstring, because it is
    the cost of the design and someone may want to argue with it. The
    exact answer means modelling every expansion bash performs — five
    rounds of review each found another one, and each near-miss was a
    command running with the wrong argv. The refusal offers quoting,
    which makes these run unchanged.
    """
    assert first_shell_significant_character(cmd) is not None
    rewritten = quote_words_containing_shell_syntax(cmd)
    assert first_shell_significant_character(rewritten) is None, rewritten


@pytest.mark.parametrize(
    "cmd,refused,flagged",
    [
        # Both: a control character composes a command AND changes the argv.
        ("echo hi; true", True, True),
        ("cat a.txt | tr a-z A-Z", True, True),
        ("echo $HOME", True, True),
        # Refusal only: these change the argv but compose nothing. The
        # guard gates the codex bridge, where a real shell runs the
        # line, and widening it to every interpretable character would
        # put the operator in front of `ls -la` for its hyphen.
        ("ls *.py", True, False),
        ("echo hi # note", True, False),
        ("echo ~", True, False),
        # Guard only: a literal `$` composes nothing, but reading it as
        # suspicious costs only an approval prompt.
        ('echo "$"', True, True),
        ("echo hi", False, False),
        ('echo "; rm -rf /"', False, False),
    ],
)
def test_the_two_predicates_answer_two_questions(cmd, refused, flagged):
    """They overlap and diverge on purpose.

    An earlier version asserted containment — anything refused is also
    flagged — and it passed only because its cases happened to hold no
    counterexample. Each predicate reads what its own consequence
    justifies: over-reading costs an approval prompt on one side and a
    refused command on the other.
    """
    assert (first_shell_significant_character(cmd) is not None) is refused
    assert command_contains_unquoted_shell_control(cmd) is flagged


_SWEEP_TEMPLATES = [
    "echo a{c}b",
    "echo {c}",
    "echo a {c} b",
    "echo {c}b",
    "echo 'a{c}b'",
    'echo "a{c}b"',
    "echo a\\{c}b",
    'echo "a\\{c}b"',
    "echo ${c}x",
    'echo "${c}x"',
]

# Single characters are not enough: brace expansion, a tilde after an
# assignment, a bracket glob that closes and an escaped blank before a
# `#` all need two characters to exist, and round 4 of review found
# every one of them in the gap that left.
_SWEEP_PAIR_TEMPLATES = ["echo x{a}y{b}z", "echo {a}{b}", "echo {a}x {b}y"]

# Constructs worth naming even though the sweeps generate most of them.
_NAMED_CONSTRUCTS = [
    "echo {a,b}", "echo {1..3}", "echo {a{b}c,d}", "echo x{a,b}y", "echo {a}",
    "echo {}", "echo {a,}", "echo a{b}c", "echo HOME=~", "echo PATH=foo:~",
    "echo a=~/x", "echo ~/x", "echo x~", "echo foo:~", "echo ~x",
    "echo --foo=~", "echo a-b=~", "echo \\ #x", "echo \\ ~", "echo a\\ #b",
    "echo hi\\\n", "echo [", "echo a[b", "echo [ab", "echo [a]", "echo a[bc]d",
    "echo []", "echo a]b", "echo [a\\]", "echo {a\\,b}", 'echo ""#x',
    'echo ""~', "echo hi \\\n there", "git diff -U2 -- a.py", "ls -la /tmp",
]


def _sweep_corpus():
    """Every command the differential compares against bash."""
    for char in string.punctuation + " \t\n\r":
        for template in _SWEEP_TEMPLATES:
            yield template.format(c=char)
    for first, second in itertools.product(string.punctuation, repeat=2):
        for template in _SWEEP_PAIR_TEMPLATES:
            yield template.format(a=first, b=second)
    yield from _NAMED_CONSTRUCTS


def _bash_word_vector(cmd: str, cwd: str):
    """The argv bash would build for *cmd*, or None if bash refuses it."""
    result = subprocess.run(
        ["bash", "-c", 'printf "%s\\0" ' + cmd],
        capture_output=True,
        cwd=cwd,
    )
    if result.returncode:
        return None
    return result.stdout.decode(errors="replace").split("\0")[:-1]


@pytest.fixture(scope="module")
def bash_differential():
    """(cmd, bash_argv, shlex_argv) for the whole corpus, computed once."""
    rows = []
    with tempfile.TemporaryDirectory() as empty:
        for cmd in _sweep_corpus():
            expected = _bash_word_vector(cmd, empty)
            if expected is None:
                continue
            try:
                actual = shlex.split(cmd)
            except ValueError:
                continue
            rows.append((cmd, expected, actual))
    return rows


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_nothing_the_rule_allows_runs_differently_under_bash(bash_differential):
    """The guarantee, checked against the thing it is about.

    One-directional on purpose. "Refuses exactly when bash differs"
    would need a model of every expansion bash performs, and five
    rounds of review showed that model is a shell. "Never allows a
    command bash would build differently" is what actually protects the
    caller, and an allow-list of inert characters can satisfy it.

    The corpus sweeps every punctuation character through ten
    positions, every ordered pair through three more, and the named
    constructs the review rounds turned up.
    """
    unsound = [
        f"{cmd!r}: bash={expected!r} shlex={actual!r}"
        for cmd, expected, actual in bash_differential
        if first_shell_significant_character(cmd) is None and actual != expected
    ]
    assert unsound == [], (
        "these were allowed but bash builds a different argv:\n  "
        + "\n  ".join(unsound)
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_sweep_would_notice_a_gap(bash_differential):
    """A positive control for the differential above.

    A one-directional assertion passes trivially if the rule allows
    nothing, or if the corpus holds no divergent command. Both halves
    have to be present for the check above to mean anything.
    """
    allowed = [c for c, _e, _a in bash_differential
               if first_shell_significant_character(c) is None]
    divergent = [c for c, e, a in bash_differential if e != a]
    assert allowed, "the rule allows nothing, so soundness is vacuous"
    assert divergent, "the corpus holds no divergent command to catch"
    # A collapse detector, not an exact count: the number moves when
    # templates change, but should never fall to a handful.
    assert len(bash_differential) > 1000, (
        f"the corpus shrank to {len(bash_differential)} commands"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_quoting_remedy_is_bounded_by_construction(bash_differential):
    """What the refusal hands back must be safe AND must work.

    Round 2 removed a `bash -lc` suggestion because no check could
    bound what it would run. Quoting is different in kind: the rewrite
    is inert to bash and to shlex alike, so its argv is its words —
    and this asserts exactly that, over every refused command in the
    corpus, rather than trusting the argument.
    """
    with tempfile.TemporaryDirectory() as empty:
        broken = []
        for cmd, _expected, _actual in bash_differential:
            if first_shell_significant_character(cmd) is None:
                continue
            rewritten = quote_words_containing_shell_syntax(cmd)
            if rewritten is None:
                continue
            if first_shell_significant_character(rewritten) is not None:
                broken.append(f"{cmd!r} -> {rewritten!r} is still refused")
                continue
            bash_argv = _bash_word_vector(rewritten, empty)
            if bash_argv is not None and bash_argv != shlex.split(rewritten):
                broken.append(f"{cmd!r} -> {rewritten!r} still diverges")
        assert broken == [], "\n  ".join(broken)



@pytest.mark.parametrize(
    "word,expected",
    [
        ("eval", "builtin"),
        ("exec", "builtin"),
        ("source", "builtin"),
        (".", "builtin"),
        ("command", "builtin"),
        ("builtin", "builtin"),
        # codex round 8: `trap 'dd ...' EXIT` runs its command later,
        # and naming it one-by-one is what the inversion avoids —
        # these fall out of "a builtin is not a program" rather than
        # from a list of the ones that dispatch.
        ("trap", "builtin"),
        ("mapfile", "builtin"),
        ("readarray", "builtin"),
        ("enable", "builtin"),
        ("complete", "builtin"),
        ("coproc", "keyword"),
        ("FOO+=x", "assignment"),
        ("arr[0]+=v", "assignment"),
        # Builtins that are also real binaries behave the same either
        # way, so refusing them would cost without buying anything.
        ("test", None),
        ("[", None),
        ("true", None),
        ("kill", None),
        ("if", "keyword"),
        ("time", "keyword"),
        ("{", "keyword"),
        ("FOO=x", "assignment"),
        ("foo_1=y", "assignment"),
        ("arr[0]=v", "assignment"),
        # Not assignments: bash reports "command not found" for these,
        # so treating them as grammar would be a false refusal — the
        # class codex flagged in round 4 with `--foo=~`.
        ("--foo=bar", None),
        ("a-b=x", None),
        ("=x", None),
        # Ordinary programs, including builtins that are also real
        # binaries and behave the same either way.
        ("ls", None),
        ("echo", None),
        ("printf", None),
        ("./script.sh", None),
    ],
)
def test_command_position_grammar_is_named(word, expected):
    """#3187, reached through #3129: a word in command position may be
    grammar rather than a program.

    The character allow-list cannot see this — every character in
    ``eval`` and ``FOO=x`` is inert. It began as containment for a
    backend that rebuilt a bash script from the vector it was handed,
    where such a word ran a program ``BinaryPolicy`` never saw. That
    backend execs argv now (#3187), so the word fails as a missing
    executable instead; the rule stays because "run the thing eval
    would have run" is still not a request this tool can honour, and
    saying so beats an exit code of 127.
    """
    result = command_word_is_shell_grammar(word)
    if expected is None:
        assert result is None, (word, result)
    else:
        assert result is not None and expected in result, (word, result)


# Taken from bash 5.2, which is what the Linux CI runner has. Stored
# rather than asked, because macOS ships bash 3.2: its `compgen -k`
# omits `coproc` and its `compgen -b` omits mapfile/readarray/compopt,
# so a differential that only asked the LOCAL shell passed on a
# developer machine and would have failed on CI. Codex round 8 caught
# exactly that.
_BASH_5_RESERVED_WORDS = set(
    "! [[ ]] { } case coproc do done elif else esac fi for function if "
    "in select then time until while".split()
)
# Measured inside alpine:3.19 — the image DockerExecutor uses for a
# script it calls "bash" and then runs with `sh`, where /bin/sh is
# BusyBox. `chdir` is the one builtin ash has that bash does not, and it
# ran successfully under the default backend while the local backend
# reported command not found (codex round 9).
_BUSYBOX_ASH_BUILTINS = {"chdir"}

_BASH_5_BUILTINS_THAT_ARE_NOT_PROGRAMS = set(
    ". : alias bg bind break builtin caller cd command compgen compopt "
    "complete continue declare dirs disown enable eval exec exit export "
    "fc fg getopts hash help history jobs let local logout mapfile popd "
    "pushd read readarray readonly return set shift shopt source suspend "
    "times trap type typeset ulimit umask unalias unset wait".split()
)


@pytest.mark.parametrize(
    "word",
    sorted(
        _BASH_5_RESERVED_WORDS
        | _BASH_5_BUILTINS_THAT_ARE_NOT_PROGRAMS
        | _BUSYBOX_ASH_BUILTINS
    ),
)
def test_the_guard_knows_every_word_either_shell_treats_as_grammar(word):
    """Version-proof AND shell-proof: stored snapshots, not this box.

    The live check below still runs and catches anything a newer bash
    adds. This one catches the two skews it cannot: a developer shell
    OLDER than the runner's (how `coproc` reached review), and a
    DIFFERENT shell than the one being asked — the default backend runs
    BusyBox ash inside alpine, not the bash this test can call.
    """
    assert command_word_is_shell_grammar(word) is not None, word


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_guard_knows_what_the_local_bash_reports():
    """And whatever this machine's bash adds on top.

    A hard-coded list of shell grammar is the shape this ticket spent
    six rounds learning to distrust, so it is checked from two
    directions rather than trusted from none.
    """
    version = subprocess.run(
        ["bash", "-c", "echo $BASH_VERSION"], capture_output=True, text=True
    ).stdout.strip()
    words = set()
    for probe in ("compgen -k", "compgen -b"):
        reported = subprocess.run(
            ["bash", "-c", probe], capture_output=True, text=True
        )
        words |= set(reported.stdout.split())
    assert words, "bash reported nothing; the probe is broken"

    programs = {"echo", "printf", "test", "[", "true", "false", "pwd", "kill"}
    missing = {
        w for w in words - programs if command_word_is_shell_grammar(w) is None
    }
    assert missing == set(), (
        f"bash {version} treats these as grammar and the guard does not "
        f"know them: {missing}"
    )


def test_compound_guard_handles_non_string():
    # ``argv`` lists go straight through BinaryPolicy.evaluate; the
    # helper is for raw command strings and gracefully no-ops on
    # anything else.
    assert command_contains_unquoted_shell_control(None) is False  # type: ignore[arg-type]
    assert command_contains_unquoted_shell_control(["ls", "-la"]) is False  # type: ignore[arg-type]


# --- Subcommand policy: an allow-listed binary narrowed to named invocations ---

from kestrel_sovereign.features.computer_use.policy import (  # noqa: E402
    SubcommandPolicy,
    SubcommandPolicyError,
    subcommand_policies_from_config,
)

_GIT_READS = {
    "allow": ["status", "log", "show", "diff", "rev-parse"],
    "value_options": ["-C"],
    "flag_options": ["--no-pager"],
    "deny_options": ["--output"],
}


def _git_policy() -> BinaryPolicy:
    return BinaryPolicy(
        allow=["git", "ls"],
        deny=[],
        subcommands=subcommand_policies_from_config({"git": _GIT_READS}, auto_approved=["git", "ls"]),
    )


@pytest.mark.parametrize("argv, rule", [
    (["git", "status"], "allow:git:status"),
    (["git", "-C", "/repo", "status", "--short"], "allow:git:status"),
    (["git", "--no-pager", "log", "-1", "--format=%H"], "allow:git:log"),
    (["git", "-C", "/repo", "--no-pager", "diff", "--stat", "main...HEAD"], "allow:git:diff"),
    (["git", "log", "--oneline"], "allow:git:log"),
    ("git -C /repo status --short --branch", "allow:git:status"),
])
def test_a_listed_subcommand_is_pre_approved(argv, rule):
    result = _git_policy().evaluate(argv)
    assert (result.decision, result.rule) == (Decision.ALLOW, rule)


@pytest.mark.parametrize("argv, rule", [
    # Writes are not listed, so they queue like an unlisted binary.
    (["git", "reset", "--hard"], "subcommand:git:reset"),
    (["git", "-C", "/repo", "clean", "-fdx"], "subcommand:git:clean"),
    (["git", "push", "--force"], "subcommand:git:push"),
    # ``-c core.fsmonitor=<cmd>`` runs <cmd>: an unlisted leading option queues.
    (["git", "-c", "core.fsmonitor=touch /tmp/x", "status"], "subcommand_option:git:-c"),
    (["git", "--git-dir=/elsewhere/.git", "status"], "subcommand_option:git:--git-dir=/elsewhere/.git"),
    # A value inside a flag token escapes path vetting, so it is never accepted.
    (["git", "-C=/repo", "status"], "subcommand_option:git:-C=/repo"),
    (["git", "-C/repo", "status"], "subcommand_option:git:-C/repo"),
    # A value option with no value, or no subcommand at all.
    (["git", "-C"], "no_subcommand:git"),
    (["git"], "no_subcommand:git"),
    (["git", "--no-pager"], "no_subcommand:git"),
    # ``--output`` writes a file; git takes unambiguous prefixes of long options.
    (["git", "diff", "--output=/tmp/x"], "subcommand_deny_option:git:diff:--output"),
    (["git", "diff", "--output", "/tmp/x"], "subcommand_deny_option:git:diff:--output"),
    (["git", "log", "-p", "--outp=/tmp/x"], "subcommand_deny_option:git:log:--output"),
])
def test_anything_else_queues(argv, rule):
    result = _git_policy().evaluate(argv)
    assert (result.decision, result.rule) == (Decision.REQUIRE_APPROVAL, rule)


def test_a_binary_without_a_policy_is_allowed_whole():
    assert _git_policy().evaluate(["ls", "-la", "/x"]).rule == "allow:ls"


def test_the_deny_list_still_wins_over_a_subcommand_policy():
    policy = _git_policy()
    policy.deny.append("git")
    assert policy.evaluate(["git", "status"]).decision is Decision.DENY


def test_the_compound_guard_runs_before_the_subcommand_policy():
    result = _git_policy().evaluate("git status; rm -rf /")
    assert (result.decision, result.rule) == (Decision.REQUIRE_APPROVAL, "compound_command:allow:git")


def test_a_short_deny_option_matches_exactly():
    policy = SubcommandPolicy(allow=frozenset({"grep"}), deny_options=frozenset({"-O"}))
    assert policy.evaluate("git", ["grep", "-O", "x"]).decision is Decision.REQUIRE_APPROVAL
    assert policy.evaluate("git", ["grep", "-n", "x"]).decision is Decision.ALLOW


def test_no_config_means_no_policies():
    assert subcommand_policies_from_config(None, auto_approved=["git"]) == {}


@pytest.mark.parametrize("raw, message", [
    (["git"], "must be a table of binary"),
    ({"git": ["status"]}, "auto_approved_subcommands.git must be a table"),
    ({"gh": {"allow": ["pr"]}}, "not in auto_approved_binaries"),
    ({"git": {"allow": ["status"], "allowed": ["log"]}}, "unknown keys ['allowed']"),
    ({"git": {"allow": []}}, "must name at least one subcommand"),
    ({"git": {}}, "must name at least one subcommand"),
    ({"git": {"allow": "status"}}, "git.allow must be a list of non-empty strings"),
    ({"git": {"allow": ["status", ""]}}, "git.allow must be a list of non-empty strings"),
    ({"git": {"allow": [" status"]}}, "git.allow must be a list of non-empty strings"),
    ({"git": {"allow": ["-C"]}}, "git.allow must list subcommands, not options"),
    ({"git": {"allow": ["status"], "value_options": ["C"]}}, "git.value_options must list options"),
    ({"git": {"allow": ["status"], "deny_options": [1]}}, "git.deny_options must be a list"),
])
def test_a_malformed_policy_is_refused_not_dropped(raw, message):
    with pytest.raises(SubcommandPolicyError) as raised:
        subcommand_policies_from_config(raw, auto_approved=["git"])
    assert message in str(raised.value)


# --- #4104: the argv path check never raises and never fails open -----------

import errno  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

from kestrel_sovereign.features.computer_use.policy import (  # noqa: E402
    ArgvPathResult,
    evaluate_argv_paths,
)

_POSIX_LIMITS = pytest.mark.skipif(
    not hasattr(os, "pathconf"), reason="filesystem name limits are read with pathconf"
)


def python_c_program(size: int) -> str:
    """A ``python -c`` program of exactly ``size`` bytes, with no ``/`` or ``'``."""
    head = 'import sys; sys.stdout.write("ran"); pad = "'
    return head + "x" * (size - len(head) - 1) + '"'


def _roots(tmp_path: Path) -> tuple[PathPolicy, Path]:
    """A policy allowing ``proj`` and denying ``secret``, and a cwd outside both."""
    (tmp_path / "proj").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    policy = PathPolicy(
        allow=[str(tmp_path / "proj")], deny=[str(tmp_path / "secret")]
    )
    return policy, elsewhere


@_POSIX_LIMITS
def test_a_long_python_c_token_gets_the_short_token_decision(tmp_path: Path):
    """C2: a component longer than the name limit cannot name a file."""
    policy, elsewhere = _roots(tmp_path)
    long_program = python_c_program(372)
    assert len(long_program.encode()) == 372
    # What raised on 2026-11-14 (reproduced, not observed): the probe of this
    # token, relative to a cwd outside every allowed root.
    with pytest.raises(OSError) as probed:
        os.stat(elsewhere / long_program)
    assert probed.value.errno == errno.ENAMETOOLONG

    long = evaluate_argv_paths(["python", "-c", long_program], policy, cwd=elsewhere)
    short = evaluate_argv_paths(
        ["python", "-c", python_c_program(60)], policy, cwd=elsewhere
    )

    assert long == short == ArgvPathResult(Decision.ALLOW, "no_path_args")


def test_a_deny_listed_prefix_with_a_long_tail_is_still_denied(tmp_path: Path):
    """C1: the deny check runs before the probe and stays first."""
    policy, _ = _roots(tmp_path)
    (tmp_path / "secret").mkdir()
    token = str(tmp_path / "secret" / python_c_program(372))

    result = evaluate_argv_paths(["cat", token], policy)

    assert result.decision is Decision.DENY
    assert result.rule == f"deny:{tmp_path / 'secret'}"


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root"
)
def test_a_probe_denied_permission_requires_approval(tmp_path: Path):
    """C3: a parent the probe may not search does not read as "no file"."""
    policy, _ = _roots(tmp_path)
    locked = tmp_path / "locked"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "f").write_text("data")
    expected = str(Path(os.path.realpath(tmp_path)) / "locked" / "inner" / "f")
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            os.stat(locked / "inner" / "f")
        result = evaluate_argv_paths(["cat", str(locked / "inner" / "f")], policy)
    finally:
        locked.chmod(0o700)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:EACCES", expected
    )


@_POSIX_LIMITS
@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root"
)
def test_a_long_ascii_token_under_a_parent_the_probe_may_not_search_requires_approval(
    tmp_path: Path,
):
    """C3, not C2: where the probe could not look, the filesystem gave no
    answer about the name, and a limit ``pathconf`` reports does not switch
    approval off by itself, even for an ASCII name over it."""
    policy, _ = _roots(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    program = python_c_program(372)
    assert len(program) > os.pathconf(locked, "PC_NAME_MAX")
    token = str(locked / program)
    expected = str(Path(os.path.realpath(locked)) / program)
    locked.chmod(0)
    try:
        with pytest.raises(OSError) as probed:
            os.stat(token)
        result = evaluate_argv_paths(["cat", token], policy)
    finally:
        locked.chmod(0o700)

    if probed.value.errno == errno.ENAMETOOLONG and sys.platform not in (
        "darwin",
        "linux",
    ):
        pytest.skip(
            "this kernel checks a name's length before search permission, so "
            "its own ENAMETOOLONG proves the name cannot exist"
        )
    assert probed.value.errno == errno.EACCES
    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:EACCES", expected
    )


def _locked_multibyte_file(tmp_path: Path, characters: int) -> tuple[Path, Path]:
    """``locked/<characters CJK characters>``, a file, and ``locked``."""
    locked = tmp_path / "locked"
    locked.mkdir()
    target = locked / ("一" * characters)
    try:
        target.write_text("data")
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        pytest.skip(
            "this filesystem counts a name's bytes, so no name longer in bytes "
            "than its limit can exist here"
        )
    return target, locked


_PERMISSIONS = pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root"
)


@_POSIX_LIMITS
@_PERMISSIONS
def test_an_existing_multibyte_name_behind_an_unsearchable_parent_requires_approval(
    tmp_path: Path,
):
    """C3, not C2: a name longer in bytes than ``PC_NAME_MAX`` can still exist.

    APFS reports 255 and counts UTF-16 units, so these 100 characters are
    300 bytes and a real file. Counting bytes proved it could not exist, and
    the probe's EACCES then allowed the read without approval.
    """
    policy, _ = _roots(tmp_path)
    target, locked = _locked_multibyte_file(tmp_path, 100)
    assert len(os.fsencode(target.name)) > os.pathconf(locked, "PC_NAME_MAX")
    expected = str(Path(os.path.realpath(locked)) / target.name)
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            os.stat(target)
        result = evaluate_argv_paths(["cat", str(target)], policy)
    finally:
        locked.chmod(0o700)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:EACCES", expected
    )


@_POSIX_LIMITS
@_PERMISSIONS
def test_a_name_limit_not_counted_in_bytes_does_not_prove_absence(
    tmp_path: Path, monkeypatch
):
    """The same case on any filesystem: one whose limit (here 100) counts
    characters holds a 50-character, 150-byte CJK name. Only the probe can
    say whether it exists, and behind a parent it may not search it cannot."""
    policy, _ = _roots(tmp_path)
    target, locked = _locked_multibyte_file(tmp_path, 50)
    real_pathconf = os.pathconf

    def pathconf(path, name):
        if name == "PC_NAME_MAX" and os.path.realpath(path) == os.path.realpath(locked):
            return 100
        return real_pathconf(path, name)

    monkeypatch.setattr(os, "pathconf", pathconf)
    locked.chmod(0)
    try:
        result = evaluate_argv_paths(["cat", str(target)], policy)
    finally:
        locked.chmod(0o700)

    assert result.decision is Decision.REQUIRE_APPROVAL
    assert result.rule == "no_match:probe_error:EACCES"


@_POSIX_LIMITS
def test_a_long_non_ascii_name_the_kernel_refuses_is_not_a_path(tmp_path: Path):
    """C2 for any name, once the filesystem itself refuses the component:
    a ``python -c`` program printing non-ASCII text gets the short decision."""
    policy, elsewhere = _roots(tmp_path)
    limit = os.pathconf(elsewhere, "PC_NAME_MAX")
    program = 'print("' + "é" * (limit + 1) + '")'
    with pytest.raises(OSError) as probed:
        os.stat(elsewhere / program)
    assert probed.value.errno == errno.ENAMETOOLONG
    probed_path = Path(os.path.realpath(elsewhere)) / program
    assert len(os.fsencode(probed_path)) < os.pathconf(elsewhere, "PC_PATH_MAX")

    long = evaluate_argv_paths(["python3", "-c", program], policy, cwd=elsewhere)
    short = evaluate_argv_paths(
        ["python3", "-c", 'print("é")'], policy, cwd=elsewhere
    )

    assert long == short == ArgvPathResult(Decision.ALLOW, "no_path_args")


def _over_long_name_in_a_path_too_long_in_total(tmp_path: Path, character: str) -> str:
    """A name of ``character`` one over ``PC_NAME_MAX``, under real directories
    deep enough that the whole path reaches ``PC_PATH_MAX`` in bytes."""
    limit = os.pathconf(tmp_path, "PC_NAME_MAX")
    path_limit = os.pathconf(tmp_path, "PC_PATH_MAX")
    name = character * (limit + 1)
    segment = "d" * min(limit, 200)
    parent = Path(os.path.realpath(tmp_path))
    while len(os.fsencode(parent / name)) < path_limit:
        parent = parent / segment
        parent.mkdir()
    token = str(parent / name)
    assert len(os.fsencode(token)) >= path_limit
    with pytest.raises(OSError) as probed:
        os.stat(token)
    assert probed.value.errno == errno.ENAMETOOLONG
    return token


@_POSIX_LIMITS
def test_a_long_non_ascii_name_in_a_path_too_long_in_total_requires_approval(
    tmp_path: Path,
):
    """C3: ENAMETOOLONG for a path longer in total than ``PC_PATH_MAX`` may be
    about its total length, so even an over-long name in it proves nothing."""
    policy, _ = _roots(tmp_path)
    token = _over_long_name_in_a_path_too_long_in_total(tmp_path, "é")

    result = evaluate_argv_paths(["cat", token], policy)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:ENAMETOOLONG", token
    )


@_POSIX_LIMITS
def test_a_long_ascii_name_in_a_path_too_long_in_total_requires_approval(
    tmp_path: Path,
):
    """C3 for an ASCII name too: the filesystem's ENAMETOOLONG may be about
    the total, and a name counted over the limit does not prove it is not."""
    policy, _ = _roots(tmp_path)
    token = _over_long_name_in_a_path_too_long_in_total(tmp_path, "x")

    result = evaluate_argv_paths(["cat", token], policy)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:ENAMETOOLONG", token
    )


@_POSIX_LIMITS
def test_a_total_path_too_long_requires_approval(tmp_path: Path):
    """C3: ENAMETOOLONG with every component within the limit proves nothing."""
    policy, _ = _roots(tmp_path)
    component = "d" * min(os.pathconf(tmp_path, "PC_NAME_MAX"), 200)
    depth = os.pathconf(tmp_path, "PC_PATH_MAX") // (len(component) + 1) + 1
    token = str(tmp_path.joinpath(*[component] * depth))
    with pytest.raises(OSError) as probed:
        os.stat(token)
    assert probed.value.errno == errno.ENAMETOOLONG

    result = evaluate_argv_paths(["cat", token], policy)

    assert result.decision is Decision.REQUIRE_APPROVAL
    assert result.rule == "no_match:probe_error:ENAMETOOLONG"


@_POSIX_LIMITS
@pytest.mark.parametrize("failure", ["raises", "no_limit"])
@pytest.mark.parametrize("limit_name", ["PC_NAME_MAX", "PC_PATH_MAX"])
def test_a_limit_pathconf_cannot_report_requires_approval(
    tmp_path: Path, monkeypatch, limit_name: str, failure: str
):
    """C2 needs both limits: without either one the filesystem's ENAMETOOLONG
    proves nothing, so the issue's first token is no longer "not a path"."""
    policy, elsewhere = _roots(tmp_path)
    program = python_c_program(372)
    assert evaluate_argv_paths(
        ["python", "-c", program], policy, cwd=elsewhere
    ) == ArgvPathResult(Decision.ALLOW, "no_path_args")
    real_pathconf = os.pathconf

    def pathconf(path, name):
        if name != limit_name:
            return real_pathconf(path, name)
        if failure == "raises":
            raise OSError(errno.EINVAL, "Invalid argument", os.fspath(path))
        return -1

    monkeypatch.setattr(os, "pathconf", pathconf)

    result = evaluate_argv_paths(["python", "-c", program], policy, cwd=elsewhere)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL,
        "no_match:probe_error:ENAMETOOLONG",
        str(Path(os.path.realpath(elsewhere)) / program),
    )


def test_an_io_error_from_the_probe_requires_approval(tmp_path: Path, monkeypatch):
    """C3: an I/O error neither allows the path nor raises."""
    policy, _ = _roots(tmp_path)
    target = Path(os.path.realpath(tmp_path)) / "flaky.txt"
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if os.fspath(path) == str(target):
            raise OSError(errno.EIO, "Input/output error", str(target))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)

    result = evaluate_argv_paths(["cat", str(target)], policy)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match:probe_error:EIO", str(target)
    )


def test_a_token_that_cannot_be_resolved_requires_approval(tmp_path: Path):
    """C1: ``~user`` naming no user raises from ``expanduser``; it is not ALLOW."""
    policy, _ = _roots(tmp_path)
    token = "~kestrel-no-such-user-4104/notes.txt"
    with pytest.raises(RuntimeError):
        Path(token).expanduser()

    result = evaluate_argv_paths(["cat", token], policy)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "unresolvable:RuntimeError", token
    )


@pytest.mark.parametrize("denied_first", [True, False])
def test_an_unresolvable_token_does_not_hide_a_denied_one(
    tmp_path: Path, denied_first: bool
):
    """C1a: an unresolvable token asks for approval and the loop goes on, so
    a deny-listed token in the same call is still DENY, in either order."""
    policy, _ = _roots(tmp_path)
    (tmp_path / "secret").mkdir()
    unresolvable = "~kestrel-no-such-user-4104/notes.txt"
    denied = str(tmp_path / "secret" / "key")
    tokens = [denied, unresolvable] if denied_first else [unresolvable, denied]

    result = evaluate_argv_paths(["cat", *tokens], policy)

    assert result.decision is Decision.DENY
    assert result.rule == f"deny:{tmp_path / 'secret'}"


def test_a_command_shlex_cannot_tokenize_is_denied(tmp_path: Path):
    """C1: no argument of an untokenizable string can be vetted."""
    policy, _ = _roots(tmp_path)

    result = evaluate_argv_paths('cat "unterminated', policy)

    assert result.decision is Decision.DENY
    assert result.rule == "unparseable_argv:No closing quotation"


# --- #4478: an argv token with a ``..`` segment is resolved, not skipped ------

from kestrel_sovereign.features.computer_use.path_safety import (  # noqa: E402
    resolve_realpath,
)
from kestrel_sovereign.features.computer_use.policy import (  # noqa: E402
    _resolve_argv_token,
)


def _real(path: Path) -> str:
    return os.path.realpath(path)


@pytest.mark.parametrize("shape", ["relative", "absolute", "home"])
def test_a_dotdot_token_into_a_deny_listed_path_is_denied(
    tmp_path: Path, monkeypatch, shape: str
):
    """C5: a ``..`` token is checked against ``deny_paths``, not skipped."""
    policy, elsewhere = _roots(tmp_path)
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "creds").write_text("keys")
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    token, cwd = {
        "relative": ("../secret/creds", elsewhere),
        "absolute": (f"{elsewhere}/../secret/creds", None),
        "home": ("~/../secret/creds", None),
    }[shape]

    result = evaluate_argv_paths(["cat", token], policy, cwd=cwd)

    assert result == ArgvPathResult(
        Decision.DENY,
        f"deny:{tmp_path / 'secret'}",
        _real(tmp_path / "secret" / "creds"),
    )


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")
def test_a_dotdot_after_a_symlink_names_the_file_beside_its_target(tmp_path: Path):
    """D2: ``link/../x`` is ``x`` beside the link's target, as the binary opens
    it. Collapsed lexically it would be ``x`` beside the link, which is not
    deny-listed here."""
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "vault" / "inner").mkdir(parents=True)
    (tmp_path / "vault" / "creds").write_text("keys")
    (work / "link").symlink_to(tmp_path / "vault" / "inner")
    policy = PathPolicy(allow=[], deny=[str(tmp_path / "vault" / "creds")])
    token = "link/../creds"
    lexical = Path(os.path.normpath(work / token))
    assert lexical == work / "creds"
    assert policy.evaluate(lexical, write=False).decision is not Decision.DENY

    result = evaluate_argv_paths(["cat", token], policy, cwd=work)

    assert result == ArgvPathResult(
        Decision.DENY,
        f"deny:{tmp_path / 'vault' / 'creds'}",
        _real(tmp_path / "vault" / "creds"),
    )


def test_a_dotdot_token_to_an_existing_unlisted_path_requires_approval(
    tmp_path: Path,
):
    """C5: past the deny check, a ``..`` token is an ordinary token."""
    policy, elsewhere = _roots(tmp_path)
    (tmp_path / "outside.txt").write_text("data")

    result = evaluate_argv_paths(["cat", "../outside.txt"], policy, cwd=elsewhere)

    assert result == ArgvPathResult(
        Decision.REQUIRE_APPROVAL, "no_match", _real(tmp_path / "outside.txt")
    )


@pytest.mark.parametrize(
    "tokens",
    [
        ["../proj/ok.txt"],
        ["../nothing-here.txt"],
        ["../proj/ok.txt", "../nothing-here.txt"],
    ],
)
def test_a_dotdot_by_itself_adds_no_prompt(tmp_path: Path, tokens: list[str]):
    """D4: ``..`` resolving to an allow-listed file, or to an unlisted path
    that does not exist, leaves the aggregate at ``ALLOW``."""
    policy, elsewhere = _roots(tmp_path)
    (tmp_path / "proj" / "ok.txt").write_text("hello")

    result = evaluate_argv_paths(["cat", *tokens], policy, cwd=elsewhere)

    assert result == ArgvPathResult(Decision.ALLOW, "no_path_args")


@pytest.mark.parametrize("token", ["notes\x00.txt", "../secret\x00/creds"])
def test_a_nul_token_is_skipped(tmp_path: Path, token: str):
    """D3: a NUL token cannot name a file, so it is skipped, not read as
    ``unresolvable`` (``os.path.realpath`` raises ``ValueError`` on it)."""
    policy, elsewhere = _roots(tmp_path)
    with pytest.raises(ValueError):
        os.path.realpath(elsewhere / token)

    result = evaluate_argv_paths(["cat", token], policy, cwd=elsewhere)

    assert result == ArgvPathResult(Decision.ALLOW, "no_path_args")


@pytest.mark.parametrize("denied_first", [True, False])
def test_a_nul_token_does_not_hide_a_denied_one(tmp_path: Path, denied_first: bool):
    """D3: skipping a NUL token leaves the tokens around it checked."""
    policy, elsewhere = _roots(tmp_path)
    (tmp_path / "secret").mkdir()
    nul, denied = "notes\x00.txt", "../secret/creds"
    tokens = [denied, nul] if denied_first else [nul, denied]

    result = evaluate_argv_paths(["cat", *tokens], policy, cwd=elsewhere)

    assert result == ArgvPathResult(
        Decision.DENY,
        f"deny:{tmp_path / 'secret'}",
        _real(tmp_path / "secret" / "creds"),
    )


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")
@pytest.mark.parametrize(
    "case",
    [
        "absolute",
        "relative_with_cwd",
        "relative_process_cwd",
        "home",
        "missing_leaf",
        "symlink",
    ],
)
def test_the_argv_resolver_agrees_with_resolve_realpath(
    tmp_path: Path, monkeypatch, case: str
):
    """Parity: for a token without ``..`` the argv resolver and
    ``resolve_realpath`` name the same file, so dropping step 1 changed
    nothing else."""
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "ok.txt").write_text("hello")
    (tmp_path / "home" / "notes").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "proj")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    token, cwd = {
        "absolute": (str(tmp_path / "proj" / "ok.txt"), None),
        "relative_with_cwd": ("proj/ok.txt", tmp_path),
        "relative_process_cwd": ("proj/ok.txt", None),
        "home": ("~/notes", tmp_path),
        "missing_leaf": ("proj/not-yet.txt", tmp_path),
        "symlink": ("link/ok.txt", str(tmp_path)),
    }[case]

    resolved = _resolve_argv_token(token, cwd)

    assert resolved == resolve_realpath(token, base=cwd)
    assert resolved.is_absolute()
