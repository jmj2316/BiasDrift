#!/bin/bash
# Decompress every .jsonl.gz in place (keeps the .gz files).
find . -name "*.jsonl.gz" -not -path "./.git/*" | while read -r f; do gunzip -kf "$f"; done
