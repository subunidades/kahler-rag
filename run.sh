#!/usr/bin/env bash
# Full run: setup, build Allen atlas corpus, eval untrained, train all modes, eval trained.
# Usage: bash run.sh            (add SKIP_SETUP=1 to skip the install step)
set -e
cd "$(dirname "$0")"

if [ -z "$SKIP_SETUP" ]; then
  bash setup.sh
fi

python make_atlas_docs.py

rm -f head_*.pt
python kahler_rag.py eval docs --data my_eval.jsonl | tee results_untrained.txt

for m in cosine kahler hyperkahler quaternionic; do
  python kahler_rag.py train --data my_pairs.jsonl --mode "$m"
done

python kahler_rag.py eval docs --data my_eval.jsonl | tee results_trained.txt

echo
echo "Done. Results saved in results_untrained.txt and results_trained.txt"
