#!/bin/bash
#SBATCH --job-name=matrix_bench
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

echo "========================================"
echo " MATRIX MULTIPLICATION BENCHMARK"
echo " Job ID: $SLURM_JOB_ID"
echo " Node: $(hostname)"
echo " Start: $(date)"
echo "========================================"

module load openmpi/5.0

mkdir -p results

export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,tcp
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=FALSE

make everything
CSV="results/benchmark_${SLURM_JOB_ID}.csv"

run_test() {
    local backend="$1"
    local algo="$2"
    local n="$3"
    local procs="$4"
    local threads="$5"
    local leaf="$6"
    echo ""
    echo ">>> Backend=$backend Algo=$algo N=$n Procs=$procs Threads=$threads"

    export OMP_NUM_THREADS="$threads"

    case "$backend" in
        seq)
            ./bin/bench_seq \
                --algo "$algo" --n "$n" \
                --leaf "$leaf" \
                --trials 3 --machine HPC \
                --csv "$CSV"
            ;;

        omp)
            ./bin/bench_omp \
                --algo "$algo" --n "$n" \
                --leaf "$leaf" \
                --trials 3 --machine HPC \
                --csv "$CSV"
            ;;

        mpi)
            mpirun --bind-to none -np "$procs" 	./bin/bench_mpi \
                --algo "$algo" --n "$n" \
                --leaf "$leaf" \
                --trials 3 --machine HPC \
                --csv "$CSV"
            ;;

        hybrid)
            mpirun --bind-to none -np "$procs" 	./bin/bench_hybrid \
                --algo "$algo" --n "$n" \
                --leaf "$leaf" \
                --trials 3 --machine HPC \
                --csv "$CSV"
            ;;
    esac
}

N=5000

echo ">>> Running N=$N benchmark"

# Naive: leaf does not affect the algorithm
run_test seq    naive "$N" 1 1 128
run_test omp    naive "$N" 1 4 128
run_test mpi    naive "$N" 4 1 128
run_test hybrid naive "$N" 2 2 128

# Strassen leaf-size tuning
for leaf in 64 128 256; do
    echo ""
    echo ">>> Strassen leaf-size tuning: leaf=$leaf"

    run_test seq    strassen "$N" 1 1 "$leaf"
    run_test omp    strassen "$N" 1 4 "$leaf"
    run_test mpi    strassen "$N" 4 1 "$leaf"
    run_test hybrid strassen "$N" 2 2 "$leaf"
done

echo ""
echo "========================================"
echo " Benchmark completed!"
echo " CSV: $CSV"
echo " End: $(date)"
echo "========================================"
