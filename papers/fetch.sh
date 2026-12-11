#!/usr/bin/env bash
# Download the papers listed in docs/sources.md from arXiv.
cd "$(dirname "$0")"
for id in 2409.00853 2510.18221 2302.09334 2406.15016 2507.09992 2406.00392 2402.16801 2007.02686 \
  2504.08339 1909.07528 2411.00114 2304.03442 2507.04998 2109.06780 2308.15802 2406.09787 2206.05060; do
  [ -s "$id.pdf" ] || { curl -fsSL -o "$id.pdf" "https://arxiv.org/pdf/$id" || echo "FAILED $id"; sleep 1; }
done
