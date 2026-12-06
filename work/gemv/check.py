"""Make random GEMV inputs or check the PVA result against numpy.
  python3 check.py gen M K        -> wt_s8.bin (Wt[K][M]), x_s8.bin, y_ref.npy
  python3 check.py cmp M          -> compares y_s32.bin with y_ref.npy (exact int32 match expected)"""
import sys

import numpy as np

cmd = sys.argv[1]
if cmd == "gen":
    M, K = int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(0)
    W = rng.integers(-128, 128, (M, K), dtype=np.int8)  # full int8 range: worst case for accumulator width
    x = rng.integers(-128, 128, K, dtype=np.int8)
    np.ascontiguousarray(W.T).tofile("wt_s8.bin")
    x.tofile("x_s8.bin")
    np.save("y_ref.npy", W.astype(np.int64) @ x.astype(np.int64))
    print(f"M={M} K={K}: |y|max={np.abs(np.load('y_ref.npy')).max()}")
else:
    M = int(sys.argv[2])
    ref = np.load("y_ref.npy")
    y = np.fromfile("y_s32.bin", np.int32)[:M]
    bad = np.flatnonzero(y != ref)
    print(f"exact match {M - bad.size}/{M}")
    if bad.size:
        print("first mismatches (m, pva, ref):", [(int(i), int(y[i]), int(ref[i])) for i in bad[:8]])
        # diagnose lane layout: does the result match an even/odd interleave within 32-lane chunks?
        perm = np.arange(M).reshape(-1, 2, 16).transpose(0, 2, 1).reshape(-1)
        print("matches even/odd interleave:", bool((y[perm] == ref).all()), bool((y == ref[perm]).all()))
