PYTHON=$(which python3)

JAX_PLATFORM_NAME=cpu \
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
taskset -c 0 \
qemu-x86_64 -cpu qemu64 "$PYTHON" ../code/parallel_ec.py
