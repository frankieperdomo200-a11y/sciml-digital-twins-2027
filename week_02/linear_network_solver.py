import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve
import matplotlib.pyplot as plt


def build_thermal_network(n: int = 80, coupling: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    diag = np.full(n, 2.0 * coupling + 0.1)
    off = np.full(n - 1, -coupling)
    A = np.diag(diag) + np.diag(off, k=1) + np.diag(off, k=-1)

    b = np.linspace(1.0, 5.0, n)
    b[0] += 50.0
    b[-1] += 10.0
    return A, b


def benchmark_solvers(A: np.ndarray, b: np.ndarray, repeats: int = 20) -> dict:
    cond_A = np.linalg.cond(A)

    t0 = time.perf_counter()
    for _ in range(repeats):
        x_solve = np.linalg.solve(A, b)
    t_solve = (time.perf_counter() - t0) / repeats * 1e3

    lu, piv = lu_factor(A)
    t0 = time.perf_counter()
    for _ in range(repeats):
        x_lu = lu_solve((lu, piv), b)
    t_lu = (time.perf_counter() - t0) / repeats * 1e3

    t0 = time.perf_counter()
    for _ in range(repeats):
        A_inv = np.linalg.inv(A)
        x_inv = A_inv @ b
    t_inv = (time.perf_counter() - t0) / repeats * 1e3

    return {
        "cond_A": cond_A,
        "x_solve": x_solve,
        "t_solve_ms": t_solve,
        "t_lu_ms": t_lu,
        "t_inv_ms": t_inv,
        "res_solve": np.linalg.norm(A @ x_solve - b),
        "res_lu": np.linalg.norm(A @ x_lu - b),
        "res_inv": np.linalg.norm(A @ x_inv - b),
        "diff_inv_vs_solve": np.max(np.abs(x_inv - x_solve)),
    }


def plot_diagnostics(x: np.ndarray, cond_values: list[float], couplings: list[float], out_path: str) -> None:
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    nodes = np.arange(len(x))
    l1, = ax1.plot(nodes, x, color="tab:blue", lw=2, label="Node state x (solve)")
    ax1.set_xlabel("Node index")
    ax1.set_ylabel("State value x", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    l2, = ax2.plot(couplings, cond_values, "o--", color="tab:red", label="Condition number cond(A)")
    ax2.set_ylabel("Condition number (log scale)", color="tab:red")
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    lines = [l1, l2]
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper right")
    ax1.set_title("Linear Network Solution & Conditioning Diagnostics")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    A, b = build_thermal_network(n=80, coupling=1.0)
    metrics = benchmark_solvers(A, b)

    print(f"cond(A):        {metrics['cond_A']:.3e}")
    print(f"solve time:     {metrics['t_solve_ms']:.4f} ms | residual: {metrics['res_solve']:.3e}")
    print(f"LU solve time:  {metrics['t_lu_ms']:.4f} ms | residual: {metrics['res_lu']:.3e}")
    print(f"inv @ b time:   {metrics['t_inv_ms']:.4f} ms | residual: {metrics['res_inv']:.3e}")
    print(f"max |x_inv-x|:  {metrics['diff_inv_vs_solve']:.3e}")

    couplings = [0.2, 0.5, 1.0, 2.0, 5.0]
    conds = [np.linalg.cond(build_thermal_network(n=80, coupling=c)[0]) for c in couplings]
    plot_diagnostics(metrics["x_solve"], conds, couplings, "week_02/network_diagnostics.png")
    print("Saved week_02/network_diagnostics.png")
