#!/usr/bin/env bash
# Build a clean, history-free copy of the release-prep tree for review: git archive + exclusions (release/PUBLIC-EXCLUDE.txt)
# + replacement of internal working names and paths in text documents and shell scripts. Local only: it does not init a repo,
# add a remote or push. Usage: scripts/export_public_tree.sh /tmp/public-tree
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${1:?usage: export_public_tree.sh DEST_DIR}
[ -e "$DEST" ] && { echo "$DEST exists; refusing to overwrite" >&2; exit 2; }
mkdir -p "$DEST"
git archive HEAD | tar -x -C "$DEST"
grep -v -E '^\s*(#|$)' release/PUBLIC-EXCLUDE.txt | while read -r pat; do
  # shellcheck disable=SC2086
  (cd "$DEST" && rm -rf $pat)
done
# internal names -> neutral wording in text documents (rules: release/name-replacements.sed); frozen data files are never touched
find "$DEST" -type f \( -name '*.md' -o -name '*.txt' \) ! -path '*/release/*' -print0 | xargs -0 sed -i -f release/name-replacements.sed
# the exclusion list and replacements file exist only to build the export; they name the internal files, so drop them from the export
rm -f "$DEST/release/PUBLIC-EXCLUDE.txt" "$DEST/release/name-replacements.sed"
find "$DEST" -type f -name '*.sh' -print0 | xargs -0 sed -i -e 's#cd "$(dirname "$0")/../.."[a-z0-9-]*#cd "$(dirname "$0")/../.."#'
echo "== files over 10 MB:"; find "$DEST" -type f -size +10M -printf '%s %p\n' || true
echo "== remaining internal names (file: count):"
N="$(printf '%s|%s|%s|%s|%s|%s' pol aris mi ra pul sar)"
grep -r -i -c -E "${N}" "$DEST" --binary-files=without-match 2>/dev/null | grep -v ':0$' | sed "s#$DEST/##" || true
