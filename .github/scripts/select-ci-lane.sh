#!/usr/bin/env bash
# Fail closed: only a verified PR merge with allowlisted content edits skips Julia.
set -euo pipefail

lane=full
reason='This event requires the full Julia suite.'
diff_file=$(mktemp)
trap 'rm -f "$diff_file"' EXIT

select_lane() {
  [[ ${GITHUB_EVENT_NAME:-} == pull_request ]] || return 0
  reason='The PR merge comparison could not be verified; running the full suite.'
  [[ ${PR_BASE_SHA:-} =~ ^[0-9a-f]{40}$ && ${PR_HEAD_SHA:-} =~ ^[0-9a-f]{40}$ && ${GITHUB_SHA:-} =~ ^[0-9a-f]{40}$ ]] || return 0
  local actual parents first second extra
  actual=$(git rev-parse --verify HEAD) || return 0
  [[ $actual == "$GITHUB_SHA" ]] || return 0
  parents=$(git show -s --format=%P HEAD) || return 0
  read -r first second extra <<< "$parents"
  [[ $first == "$PR_BASE_SHA" && $second == "$PR_HEAD_SHA" && -z $extra ]] || return 0
  git cat-file -e "$first^{commit}" || return 0
  git diff --raw --no-abbrev --no-renames --ignore-submodules=none -z "$first" HEAD -- > "$diff_file" || return 0
  reason='The verified comparison is empty or contains changes outside the documentation lane.'
  local metadata path old_mode new_mode old_oid new_oid status count=0
  while IFS= read -r -d '' metadata; do
    IFS= read -r -d '' path || return 0
    read -r old_mode new_mode old_oid new_oid status <<< "$metadata"
    [[ $old_mode == :100644 || $old_mode == :100755 ]] || return 0
    [[ ${old_mode#:} == "$new_mode" && $status == M && $old_oid != "$new_oid" ]] || return 0
    case "$path" in
      NEXT_STEPS.md|docs/zero_drive_campaign_20261117.md|docs/zero_drive_completion_protocol.md) ;;
      *) return 0 ;;
    esac
    count=$((count + 1))
  done < "$diff_file"
  (( count > 0 )) || return 0
  lane=docs
  reason='The verified PR merge contains only regular-file content edits to the three approved planning documents.'
}

select_lane
printf 'lane=%s\nreason=%s\n' "$lane" "$reason" >> "${GITHUB_OUTPUT:-/dev/stdout}"
