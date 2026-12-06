#!/usr/bin/env bash
# Temporary Git fixtures; no Julia, network, or third-party test dependencies.
set -euo pipefail
selector=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/select-ci-lane.sh
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
git init -q "$fixture/repo"
cd "$fixture/repo"
git config user.name 'CI fixture'
git config user.email 'ci-fixture@example.invalid'
git config commit.gpgsign false
git config core.filemode true
mkdir docs
printf 'initial\n' > NEXT_STEPS.md
printf 'initial\n' > docs/zero_drive_campaign_20261117.md
printf 'initial\n' > docs/zero_drive_completion_protocol.md
printf 'initial\n' > code.jl
git add .
git commit -qm base
base=$(git rev-parse HEAD)
passed=0

reset_fixture() {
  git reset --hard -q "$base"
  git clean -fdq
}

make_merge() {
  git add -A
  local tree head merge
  tree=$(git write-tree)
  head=$(printf 'PR head\n' | git commit-tree "$tree" -p "$base")
  merge=$(printf 'PR merge\n' | git commit-tree "$tree" -p "$base" -p "$head")
  git reset --hard -q "$merge"
  export GITHUB_SHA=$merge PR_BASE_SHA=$base PR_HEAD_SHA=$head GITHUB_EVENT_NAME=pull_request
}

expect() {
  local name=$1 wanted=$2 output
  output=$(GITHUB_OUTPUT=/dev/stdout bash "$selector")
  if [[ $output != "lane=$wanted"$'\n'* ]]; then
    printf 'FAIL %s: %s\n' "$name" "$output" >&2
    exit 1
  fi
  passed=$((passed + 1))
  printf 'PASS %s (%s)\n' "$name" "$wanted"
}

for path in NEXT_STEPS.md docs/zero_drive_campaign_20261117.md docs/zero_drive_completion_protocol.md; do
  reset_fixture
  printf 'changed\n' >> "$path"
  make_merge
  expect "allowlisted content: $path" docs
done
reset_fixture
for path in NEXT_STEPS.md docs/zero_drive_campaign_20261117.md docs/zero_drive_completion_protocol.md; do
  printf 'changed\n' >> "$path"
done
make_merge
expect 'all allowlisted content' docs
GITHUB_EVENT_NAME=push expect 'push' full
GITHUB_EVENT_NAME=workflow_dispatch expect 'manual' full
PR_BASE_SHA=$PR_HEAD_SHA expect 'wrong base' full
PR_HEAD_SHA=$base expect 'wrong PR head' full
GITHUB_SHA=$base expect 'wrong checkout' full
PR_BASE_SHA= expect 'missing base' full
PR_BASE_SHA=unknown expect 'invalid base' full
# Depth two includes both merge parents and the trees needed by the comparison.
git clone -q --depth=2 "file://$fixture/repo" "$fixture/shallow"
(cd "$fixture/shallow"; expect 'depth-two checkout' docs)
passed=$((passed + 1))
git clone -q --depth=1 "file://$fixture/repo" "$fixture/too-shallow"
(cd "$fixture/too-shallow"; expect 'missing parents in shallow checkout' full)
passed=$((passed + 1))

reset_fixture
make_merge
expect 'empty comparison' full
reset_fixture
printf 'changed\n' >> code.jl
make_merge
expect 'code edit' full
reset_fixture
printf 'changed\n' >> NEXT_STEPS.md
printf 'changed\n' >> code.jl
make_merge
expect 'mixed edits' full
reset_fixture
printf 'new\n' > docs/new.md
make_merge
expect 'addition' full
reset_fixture
rm NEXT_STEPS.md
make_merge
expect 'deletion' full
reset_fixture
mv NEXT_STEPS.md docs/renamed.md
make_merge
expect 'rename' full
reset_fixture
chmod +x NEXT_STEPS.md
make_merge
expect 'mode change' full
reset_fixture
rm NEXT_STEPS.md
ln -s code.jl NEXT_STEPS.md
make_merge
expect 'type change' full
reset_fixture
printf 'new\n' > $'NEXT_STEPS.md\nunexpected'
make_merge
expect 'newline path' full
reset_fixture
printf 'changed\n' >> NEXT_STEPS.md
make_merge
# A regular executable is allowed when only its contents change.
git reset --hard -q "$base"
chmod +x NEXT_STEPS.md
git add NEXT_STEPS.md
git commit -qm 'executable base'
base=$(git rev-parse HEAD)
printf 'changed\n' >> NEXT_STEPS.md
make_merge
expect 'regular executable content' docs
# Exercise a failed Git comparison without corrupting the fixture repository.
git() {
  if [[ ${1:-} == diff ]]; then return 1; fi
  command git "$@"
}
export -f git
expect 'diff failure' full
unset -f git
# A branch head is not a verified two-parent merge.
git reset --hard -q "$PR_HEAD_SHA"
GITHUB_SHA=$PR_HEAD_SHA expect 'non-merge checkout' full
printf '%s routing fixtures passed.\n' "$passed"
