#!/usr/bin/env bash
# Build the submission zip: bash scripts/package.sh <LeadingStudentID> [report.pdf]
# -> <LeadingStudentID>.zip containing the report PDF, all C/C++ sources, scripts, results and charts.
set -e
cd "$(dirname "$0")/.."
ID=${1:?usage: bash scripts/package.sh <LeadingStudentID> [report.pdf]}
REPORT=${2:-}
OUT="$ID.zip"
STAGE=$(mktemp -d)
mkdir -p "$STAGE/$ID"
cp -r include src test scripts Makefile README.md "$STAGE/$ID/"
[ -d results ] && { mkdir -p "$STAGE/$ID/results"; cp results/*.csv results/*.txt "$STAGE/$ID/results/" 2>/dev/null || true; }
[ -d charts ]  && cp -r charts "$STAGE/$ID/"
if [ -n "$REPORT" ]; then cp "$REPORT" "$STAGE/$ID/"; else echo "WARNING: no report PDF given (required by the assignment)"; fi
rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OLDPWD/$OUT" "$ID")
rm -rf "$STAGE"
echo "created $OUT:"; unzip -l "$OUT" | tail -n +4 | awk '{print $4}' | head -60