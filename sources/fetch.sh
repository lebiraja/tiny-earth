#!/usr/bin/env bash
# Shallow-clone every repo in repos.txt into sources/<group>/<repo>.
# If manifest.tsv pins a commit for it, that exact commit is checked out.
set -uo pipefail
cd "$(dirname "$0")"
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
[ -f manifest.tsv ] || printf 'group\trepo\tcommit\tcommit_date\tlicense_file\n' > manifest.tsv
grep -v '^#' repos.txt | while read -r group repo; do
  dir="$group/${repo##*/}"
  [ -d "$dir/.git" ] && continue
  pin=$(awk -F'\t' -v r="$repo" '$2==r{print $3}' manifest.tsv)
  echo ">> $repo"
  if [ -n "$pin" ]; then
    git init -q "$dir" && git -C "$dir" remote add origin "https://github.com/$repo" &&
      git -C "$dir" fetch -q --depth 1 origin "$pin" && git -C "$dir" checkout -q FETCH_HEAD ||
      echo "FAILED $repo"
  else
    git clone -q --depth 1 "https://github.com/$repo" "$dir" || { echo "FAILED $repo"; continue; }
    lic=$(cd "$dir" && ls | grep -iE '^(licen|copying)' | head -1)
    printf '%s\t%s\t%s\t%s\t%s\n' "$group" "$repo" "$(git -C "$dir" rev-parse HEAD)" \
      "$(git -C "$dir" log -1 --format=%cs)" "${lic:-none}" >> manifest.tsv
  fi
done
