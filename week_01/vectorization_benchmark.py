import time
import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=25.0, scale=2.0, size=(10_000, 16))
    weights = rng.uniform(0.5, 1.5, size=(16,))

    print(f"Array shape: {data.shape}, weights shape: {weights.shape}")

    # 1. Loop-based calculation (reference baseline)
    t0 = time.perf_counter()
    loop_out = np.empty(data.shape[0], dtype=np.float64)
    for i in range(data.shape[0]):
        total = 0.0
        for j in range(data.shape[1]):
            total += data[i, j] * weights[j]
        loop_out[i] = total / data.shape[1]
    loop_time = time.perf_counter() - t0

    # 2. Vectorized calculation along axis=1
    t0 = time.perf_counter()
    vec_out = (data * weights).mean(axis=1)
    vec_time = time.perf_counter() - t0

    max_diff = np.max(np.abs(loop_out - vec_out))
    speedup = loop_time / vec_time if vec_time > 0 else float("inf")

    print(f"Loop time:       {loop_time * 1000:.3f} ms")
    print(f"Vectorized time: {vec_time * 1000:.3f} ms")
    print(f"Speedup:         {speedup:.2f}x")
    print(f"Max abs diff:    {max_diff:.3e}")


if __name__ == "__main__":
    main()
