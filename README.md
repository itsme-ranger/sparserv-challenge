# RV-Sparse Coding Challenge — LFX Summer 2026

Implements `sparse_multiply`: converts a dense row-major matrix into CSR format
and computes `y = A * x` (SpMV) using only caller-provided buffers — zero dynamic
memory allocation inside the function.

## Build and run

```bash
# Native
make
./run

# Cross-compile for riscv64
make riscv
qemu-riscv64 ./run.rv
```

Or directly:
```bash
gcc -Wall -O2 -lm -o run challenge.c && ./run
```

## Implementation

### Phase 1 — Dense → CSR extraction

Scans A row by row. For each non-zero element at `(row, col)`:
- `values[nnz]      = A[row][col]`
- `col_indices[nnz] = col`
- `row_ptrs[row]`   records where the row starts

`row_ptrs[rows]` is set to total nnz as a sentinel.

### Phase 2 — SpMV via CSR

```
for each row i:
    y[i] = Σ values[k] * x[col_indices[k]]
           for k in [row_ptrs[i], row_ptrs[i+1])
```

The `x[col_indices[k]]` access is a **gather** — the core bottleneck in sparse
SpMV. On RISC-V with the V extension, `vluxei32.v` provides a hardware gather
that can be pipelined, which is the primary optimisation target for rv-sparse.

### Why no malloc inside sparse_multiply

Bare-metal and embedded targets (the rv-sparse use case) may have no heap
allocator. Keeping all allocation at the call site lets the caller use stack
buffers, static arrays, or a custom arena — the function works identically in
all environments.

## Test harness

100 randomised iterations:
- Rows and cols sampled uniformly from [5, 45]
- Density sampled from [0.05, 0.40]
- Reference result computed via dense multiplication
- Verification uses mixed absolute + relative tolerance (`1e-7 + 1e-7 * |y_ref|`)
