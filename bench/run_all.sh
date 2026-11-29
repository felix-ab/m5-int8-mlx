#!/bin/zsh
# The timing set of record: three repeats of each benchmark at both canvas sizes, each in a fresh process, the
# SoC idled back to 50 C before every run. About 30 minutes on an M5 Max.  PY=/path/to/python bench/run_all.sh
set -e
cd "${0:A:h}"
PY=${PY:-python3}
TAG=${TAG:-$(date +%Y%m%d)}
cool() { $PY -c "from common import cool; print('cooled:', cool(50.0, 30.0))"; }
for i in 1 2 3; do
  cool; $PY gemm.py --tokens 4326 --rounds 4 --reps 6 --out ../results/$TAG/gemm-2k-run$i.json
  cool; $PY gemm.py --tokens 16614 --rounds 4 --reps 4 --out ../results/$TAG/gemm-4k-run$i.json
  cool; $PY block.py --tokens 4326 --rounds 5 --reps 5 --out ../results/$TAG/block-2k-run$i.json
  cool; $PY block.py --tokens 16614 --rounds 4 --reps 2 --out ../results/$TAG/block-4k-run$i.json
done
