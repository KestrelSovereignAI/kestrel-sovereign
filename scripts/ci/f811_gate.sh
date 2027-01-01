#!/usr/bin/env bash
# Reject redefinitions (ruff F811) in the Python files a change touched.
#
# One script, two callers, so the check a contributor runs is the check CI
# runs (#4838):
#   - .github/workflows/ci.yml, job lint-and-imports, step f811-gate;
#   - run_tests.py --pr-checks, which runs it as a pull_request event whose
#     base is the contributor's base commit (default: origin/main).
# Why only F811, and why only changed files: see the comment on the step in
# ci.yml (#3067, #3094).
#
# Interface: the caller sets EVENT_NAME, REF, PUSH_BEFORE, PR_BASE_SHA and
# CALLED_REF (empty when absent). Run it as `bash -e scripts/ci/f811_gate.sh`,
# the runner's default shell options.

# The ruff version is pinned here and nowhere else.
RUFF_VERSION="0.16.4"

set -uo pipefail
skip() { echo "F811 gate: no changed-file set — $1"; exit 0; }

# publish.yml calls this workflow pinned to a release SHA. That gate
# validates one commit rather than reviewing a change, and `before`
# would name whatever the caller's own ref pointed at, so there is no
# base here to diff against.
[ -z "$CALLED_REF" ] || skip "called with an explicit ref ($CALLED_REF)"

case "$EVENT_NAME" in
  pull_request) base="$PR_BASE_SHA" ;;
  push)
    # Only a branch push has a meaningful predecessor. A tag push is
    # publish.yml's release gate; anchor on refs/heads/ so it cannot
    # reach the before-SHA path. The dedupe gate in ci.yml does the same.
    case "$REF" in
      refs/heads/*) base="$PUSH_BEFORE" ;;
      *) skip "ref $REF is not a branch" ;;
    esac
    ;;
  *) skip "event $EVENT_NAME carries no base" ;;
esac

# A branch's FIRST push reports an all-zeroes before-SHA, and a
# force-push reports a SHA this clone no longer contains. Both are
# expected states, not errors. Falling back to "nothing changed,
# pass" here is DELIBERATE: erroring would fail a required check on
# every new branch, and the next ordinary push re-covers the same
# files against a base that does resolve.
[ -n "$base" ] || skip "event supplied no before-SHA"
case "$base" in
  *[!0]*) ;;
  *) skip "all-zeroes before-SHA (first push of this branch)" ;;
esac
git cat-file -e "${base}^{commit}" 2>/dev/null || \
  skip "base $base is not in this clone (force-push or rewritten history)"

merge_base=$(git merge-base "$base" HEAD) || \
  skip "no merge base between $base and HEAD"

# Deletions are excluded (lowercase `d`) — there is no file left to
# lint. An unexpected git failure is NOT swallowed: it exits non-zero
# here rather than reading as an empty changed set.
list="${RUNNER_TEMP:-/tmp}/f811-changed-paths"
git diff -z --name-only --diff-filter=d "$merge_base" HEAD -- '*.py' > "$list"

changed=()
while IFS= read -r -d '' path; do changed+=("$path"); done < "$list"
[ "${#changed[@]}" -gt 0 ] || skip "no Python files changed since $merge_base"

echo "F811 gate: ${#changed[@]} changed Python file(s) since ${merge_base}"
printf '  %s\n' "${changed[@]}"
uvx "ruff@${RUFF_VERSION}" check --no-cache --force-exclude --select F811 -- "${changed[@]}"
