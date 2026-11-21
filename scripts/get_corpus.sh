#!/usr/bin/env bash
# Download the DDI corpus into data/raw/DDICorpus and unzip the 2013 release if needed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$REPO_ROOT/data/raw/DDICorpus"

if [ -d "$TARGET" ]; then
    echo "Corpus already present at $TARGET, skipping clone."
else
    git clone --depth 1 https://github.com/isegura/DDICorpus "$TARGET"
fi

# Only the XML release of the 2013 corpus is needed; skip the BRAT and Java API zips.
ZIP="$TARGET/DDICorpus-2013.zip"
if [ -d "$TARGET/DDICorpus" ]; then
    echo "Already extracted: $TARGET/DDICorpus"
elif [ -f "$ZIP" ]; then
    unzip -q "$ZIP" -d "$TARGET" -x "__MACOSX/*"
    echo "Extracted: $ZIP"
fi

echo "Folder tree (2 levels):"
find "$TARGET" -mindepth 1 -maxdepth 2 -not -path "*/.git*" -not -name "__MACOSX" | sed "s|$TARGET/||" | sort
