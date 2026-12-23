#!/usr/bin/env bash
# Uploads only what the Space serves (no tests, no tools).   bash tools/deploy.sh <empty staging folder> "message"
set -euo pipefail
cd "$(dirname "$0")/.."
stage="$1"; mkdir -p "$stage"
cp -r index.html style.css logo.svg README.md js fonts weights "$stage"/
hf upload UnikAILab/Carbon-0 "$stage" . --repo-type space --commit-message "$2"
