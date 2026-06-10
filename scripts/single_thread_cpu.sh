JAX_PLATFORM_NAME=cpu \
XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1 --xla_cpu_enable_fast_math=false --xla_cpu_max_isa=SSE4_2" \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
taskset -c 0 \
python3 ../code/parallel_ec.py
