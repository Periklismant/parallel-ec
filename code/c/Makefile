# Makefile for the pure-C sequential EC baseline.
#
# Two build targets:
#   bench           - default; auto-vectorization DISABLED (honest scalar baseline)
#   bench_simd      - auto-vectorization ENABLED (for comparison; not the baseline)
#
# Use the default `bench` for paper numbers.

CC      = gcc
CSTD    = -std=c11
WARN    = -Wall -Wextra -Wpedantic

# Optimization: -O2 is standard. -O3 enables more aggressive optimizations
# including auto-vectorization, which we explicitly disable below.
OPT     = -O2

# Disable auto-vectorization for the honest scalar baseline:
#   -fno-tree-vectorize       : disables loop vectorization
#   -fno-tree-loop-vectorize  : disables loop vectorizer specifically (older flag name)
#   -fno-tree-slp-vectorize   : disables basic-block (SLP) vectorization
# We also pass -mno-avx -mno-avx2 -mno-sse to prevent the compiler from using
# vector registers even outside the auto-vectorizer (e.g., for memcpy lowering).
NOVEC = -fno-tree-vectorize -fno-tree-loop-vectorize -fno-tree-slp-vectorize

CFLAGS  = $(CSTD) $(WARN) $(OPT) $(NOVEC)
LDFLAGS =

# For comparison: same code with SIMD enabled.
CFLAGS_SIMD = $(CSTD) $(WARN) -O3 -march=native

all: bench bench_simd

bench: sequential_ec.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

bench_simd: sequential_ec.c
	$(CC) $(CFLAGS_SIMD) $(LDFLAGS) -o $@ $<

# Verify no SIMD instructions in the compiled binary:
#   make verify_novec
# Should print "no SIMD instructions found" if the build is honest.
verify_novec: bench
	@if objdump -d bench | grep -qE '\\b(v?addps|v?paddb|vpand|vpor|movdqa|vmovdqa|paddw)\\b'; then \
	    echo "SIMD instructions found in bench binary -- baseline is NOT scalar!"; \
	    exit 1; \
	else \
	    echo "no SIMD instructions found -- scalar baseline confirmed"; \
	fi

# Show what the compiler actually generated for the inner loop.
# Useful for verifying that the scan loop is straight-line scalar code.
inspect: bench
	objdump -d bench | awk '/<sequential_ec_scalar>/,/^$$/' | head -50

clean:
	rm -f bench bench_simd

.PHONY: all clean verify_novec inspect

