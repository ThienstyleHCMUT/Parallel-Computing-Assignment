#!/usr/bin/env bash
# Usage: bash scripts/test_all.sh [N] [THREADS] [LEAF] [TRIALS]
set -e
cd "$(dirname "$0")/.."

N=${1:-500}
T=${2:-$(nproc)}
LEAF=${3:-128}
TRIALS=${4:-3}
MACHINE=${MACHINE:-$(hostname)}
CSV=results/trial_test.csv
LOG=results/trial_run.log
FLAGS="-O3 -Wall -Wextra -std=c++17 -Iinclude"
SRC="src/matrix.cpp src/algorithms.cpp"

echo "=== [1/3] Build ==="
make clean >/dev/null
make all
g++ $FLAGS -Wno-unknown-pragmas $SRC src/test_strassen.cpp -o bin/test_strassen_seq
g++ $FLAGS -fopenmp $SRC src/test_strassen.cpp -o bin/test_strassen_omp

echo "=== [2/3] Correctness test ==="
./bin/test_strassen_seq
./bin/test_strassen_omp

echo "=== [3/3] Trial benchmark (N=$N threads=$T leaf=$LEAF trials=$TRIALS) ==="
rm -f "$CSV" "$LOG"
for algo in naive strassen; do
  ./bin/bench_seq --algo $algo --n "$N" --leaf "$LEAF" --trials "$TRIALS" --machine "$MACHINE" --csv "$CSV" | tee -a "$LOG"
  OMP_NUM_THREADS=$T ./bin/bench_omp --algo $algo --n "$N" --leaf "$LEAF" --trials "$TRIALS" --machine "$MACHINE" --csv "$CSV" | tee -a "$LOG"
done

echo "=== Results ($CSV) ==="
column -t -s, "$CSV"
grep -q FAILED "$CSV" && { echo "FAILED rows found"; exit 1; }

echo "=== Median Time, Speedup, Efficiency, GFLOPS & MaxErr ($TRIALS trials) ==="
python3 - "$CSV" "$LOG" <<'EOF'
import csv, re, statistics, sys
from collections import defaultdict

times = defaultdict(list)
gflops = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        key = (r["Algorithm"], r["Backend"], int(r["Threads"]))
        times[key].append(float(r["ExecutionTime_s"]))
        gflops[key].append(float(r["GFLOPS"]))

max_errs = defaultdict(float)
pat = re.compile(r"^(\w+)\s+(\w+)\s+n=\d+\s+procs=\d+\s+threads=(\d+).*max_err=([0-9eE.+\-]+)")
with open(sys.argv[2]) as f:
    for line in f:
        m = pat.search(line)
        if m:
            key = (m.group(1), m.group(2), int(m.group(3)))
            max_errs[key] = max(max_errs[key], float(m.group(4)))

med_t = {k: statistics.median(v) for k, v in times.items()}
avg_g = {k: sum(v) / len(v) for k, v in gflops.items()}
print(f"{'Algorithm':<10} {'Backend':<8} {'Threads':>7} {'MedTime_s':>11} {'AvgGFLOPS':>11} {'Speedup':>9} {'Efficiency':>11} {'MaxErr':>12}")
for algo in ("naive", "strassen"):
    t_seq = med_t.get((algo, "seq", 1))
    for (a, be, th), t_val in sorted(med_t.items()):
        if a != algo:
            continue
        sp = (t_seq / t_val) if t_seq and t_val > 0 else 0.0
        eff = (sp / th * 100.0) if th > 0 else 0.0
        err_str = f"{max_errs[(a, be, th)]:.2e}"
        print(f"{a:<10} {be:<8} {th:>7} {t_val:>11.6f} {avg_g[(a, be, th)]:>11.3f} {sp:>8.2f}x {eff:>10.2f}% {err_str:>12}")
EOF
echo "ALL OK"
