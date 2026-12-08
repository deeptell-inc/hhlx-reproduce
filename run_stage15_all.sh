#!/bin/sh
# Regenerates results/stage15_size.json and results/stage15_systems.json (dependence on the problem size; needs the
# stage-11 results).  One OS process per job, single-threaded BLAS, the long jobs first.
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S="narma2 mackey-glass lorenz"
: > results/stage15_run.log
{
  for c in $S; do for n in 128 64 32 16; do for s in 2 3 4; do echo "point $c $n $s fine 10"; done; done; done
  for m in 10 3 1 0.3; do for c in $S; do for n in 128 64 32 16; do for s in 2 3 4; do echo "point $c $n $s coarse $m"; done; done; done; done
  echo "systems"
} | tr '\n' '\0' | xargs -0 -P 15 -n 1 sh -c 'python3 -W ignore stage15_size_dependence.py $0 2>&1 | sed "s#$PWD/##g" >> results/stage15_run.log'
python3 -W ignore stage15_size_dependence.py merge 2>&1 | sed "s#$PWD/##g" >> results/stage15_run.log
python3 -W ignore stage15_size_dependence.py table > results/stage15_table.md
python3 -W ignore stage15_size_dependence.py manifest >> results/stage15_run.log
tail -2 results/stage15_run.log
