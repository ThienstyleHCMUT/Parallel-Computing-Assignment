#!/usr/bin/env bash
# Hardware/software summary of the machine for the report (assignment: list every experimental platform).
#   bash scripts/machine_info.sh laptop-A | tee results/machine_laptop-A.txt
echo "Machine label : ${1:-$(hostname)}"
echo "Hostname      : $(hostname)"
echo "Date          : $(date)"
echo "OS            : $( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || uname -sr)"
echo "Kernel        : $(uname -r)"
if command -v lscpu >/dev/null; then
  lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|L2 cache|L3 cache|CPU max MHz" | sed 's/  */ /g'
else
  echo "CPU           : $(sysctl -n machdep.cpu.brand_string 2>/dev/null) cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
fi
if [ -r /proc/meminfo ]; then echo "RAM           : $(awk '/MemTotal/ {printf "%.1f GB", $2/1048576}' /proc/meminfo)"; fi
command -v g++      >/dev/null && echo "g++           : $(g++ --version | head -1)"
command -v mpicxx   >/dev/null && echo "mpicxx        : $(mpicxx --version 2>/dev/null | head -1)"
command -v mpirun   >/dev/null && echo "mpirun        : $(mpirun --version 2>/dev/null | head -1)"
command -v python3  >/dev/null && python3 - <<'PY'
try:
    import numpy as np
    print("numpy         :", np.__version__)
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    print("BLAS          :", blas.get("name", "?"), blas.get("version", ""))
except Exception as e:
    print("numpy         : not available", e)
PY