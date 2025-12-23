import numpy as np
import matplotlib.pyplot as plt

def cartesian_to_nd_spherical(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=float).ravel()
    n = v.shape[0]
    out = np.empty(n, dtype=float)

    r = np.linalg.norm(v)
    out[0] = r

    if n == 1:
        return out

    if r < eps:
        out[1:] = 0.0
        return out

    for i in range(n - 2):
        tail_norm = np.linalg.norm(v[i + 1 :])
        out[i + 1] = np.arctan2(tail_norm, v[i])

    # last angle
    out[n - 1] = np.arctan2(v[n - 1], v[n - 2])
    return out


def nd_spherical_to_cartesian(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float).ravel()
    n = s.shape[0]
    r = s[0]

    if n == 1:
        return np.array([r], dtype=float)

    thetas = s[1:]
    v = np.empty(n, dtype=float)

    v[0] = r * np.cos(thetas[0])

    sin_prod = 1.0
    for i in range(1, n - 1):
        sin_prod *= np.sin(thetas[i - 1])
        v[i] = r * sin_prod * np.cos(thetas[i])

    v[n - 1] = r * sin_prod * np.sin(thetas[-1])

    return v


def columns_to_spherical(A: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    S = np.empty((n, m), dtype=float)
    for j in range(m):
        S[:, j] = cartesian_to_nd_spherical(A[:, j], eps=eps)
    return S


def spherical_to_columns(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    n, m = S.shape
    A = np.empty((n, m), dtype=float)
    for j in range(m):
        A[:, j] = nd_spherical_to_cartesian(S[:, j])
    return A


def flatten_low_variance_rows_in_spherical(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S = np.asarray(S, dtype=float)
    n, _ = S.shape
    if not (0 <= k <= n):
        raise ValueError(f"k must be in [0, n]; got k={k}, n={n}")

    row_var = np.var(S, axis=1, ddof=0)
    num_flatten = n - k
    if num_flatten == 0:
        return S.copy(), row_var, np.array([], dtype=int)

    rows = np.argsort(row_var)[:num_flatten]
    S_mod = S.copy()
    means = np.mean(S_mod[rows, :], axis=1, keepdims=True)
    S_mod[rows, :] = means
    return S_mod, row_var, rows


def spherical_flatten_reconstruct_and_mse(A: np.ndarray, k: int, eps: float = 1e-12) -> dict:
    A = np.asarray(A, dtype=float)

    S = columns_to_spherical(A, eps=eps)
    S_mod, row_var, rows = flatten_low_variance_rows_in_spherical(S, k=k)
    A_rec = spherical_to_columns(S_mod)

    diff = A_rec - A
    mse_overall = float(np.mean(diff ** 2))
    mse_per_column = np.mean(diff ** 2, axis=0)

    return {
        "S": S,
        "S_mod": S_mod,
        "A_rec": A_rec,
        "row_var": row_var,
        "rows_flattened": rows,
        "mse_overall": mse_overall,
        "mse_per_column": mse_per_column,
    }



def pca_fit_transform_columns(A: np.ndarray, center: bool = True):
    A = np.asarray(A, dtype=float)
    n, m = A.shape

    if center:
        mean = np.mean(A, axis=1, keepdims=True)  # (n,1)
        X = A - mean
    else:
        mean = np.zeros((n, 1), dtype=float)
        X = A

    # SVD of centered data: X = U diag(S) Vt
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    scores = (S[:, None] * Vt)  # (r, m)
    return mean, U, S, Vt, scores


def pca_inverse_columns(mean: np.ndarray, U: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return mean + (U @ scores)


def pca_flatten_low_variance_pcs_and_mse(A: np.ndarray, k: int, center: bool = True) -> dict:
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    mean, U, S, Vt, scores = pca_fit_transform_columns(A, center=center)
    r = scores.shape[0]

    if not (0 <= k <= r):
        raise ValueError(f"k must be in [0, r]; got k={k}, r={r}")

    # Row variances in PC-score space
    row_var = np.var(scores, axis=1, ddof=0)  # (r,)

    num_flatten = r - k
    if num_flatten > 0:
        rows_to_flatten = np.argsort(row_var)[:num_flatten]
        scores_mod = scores.copy()
        means = np.mean(scores_mod[rows_to_flatten, :], axis=1, keepdims=True)
        scores_mod[rows_to_flatten, :] = means
    else:
        rows_to_flatten = np.array([], dtype=int)
        scores_mod = scores.copy()

    # Reconstruct
    A_rec = pca_inverse_columns(mean, U, scores_mod)

    # MSE
    diff = A_rec - A
    mse_overall = float(np.mean(diff ** 2))
    mse_per_column = np.mean(diff ** 2, axis=0)  # (m,)

    return {
        "mean": mean,
        "U": U,
        "S": S,
        "Vt": Vt,
        "scores": scores,
        "scores_mod": scores_mod,
        "row_var": row_var,
        "rows_flattened": rows_to_flatten,
        "A_rec": A_rec,
        "mse_overall": mse_overall,
        "mse_per_column": mse_per_column,
    }


def plot_mse_spherical_vs_pca(A: np.ndarray, ks, eps: float = 1e-12, center: bool = True):
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    r = min(n, m)

    ks = np.asarray(list(ks), dtype=int)
    if np.any(ks < 0):
        raise ValueError("All k values must be >= 0.")
    if np.any(ks > r):
        bad = ks[ks > r].tolist()
        raise ValueError(f"k values must be <= r=min(n,m)={r} so PCA is defined. Bad k(s): {bad}")

    ks_sorted = np.sort(ks)

    mse_sph = np.array(
        [spherical_flatten_reconstruct_and_mse(A, int(k), eps=eps)["mse_overall"] for k in ks_sorted],
        dtype=float,
    )
    mse_pca = np.array(
        [pca_flatten_low_variance_pcs_and_mse(A, int(k), center=center)["mse_overall"] for k in ks_sorted],
        dtype=float,
    )

    plt.figure()
    plt.plot(ks_sorted, mse_sph, marker="o", label="Spherical MSE")
    plt.plot(ks_sorted, mse_pca, marker="o", label="PCA MSE")
    plt.xlabel("k (number of rows NOT flattened)")
    plt.ylabel("Overall MSE (reconstruction in original space)")
    plt.title("MSE vs k: Spherical vs PCA")
    plt.grid(True)
    plt.legend()
    plt.show()

    return {
        "ks": ks_sorted,
        "mse_spherical": mse_sph,
        "mse_pca": mse_pca,
        "n": n,
        "m": m,
        "r": r,
    }


# --- Example ---
if __name__ == "__main__":
    rng = np.random.default_rng()
    n, m, k = 3, 50000, 2
    A = rng.normal(size=(n, m))

    out = pca_flatten_low_variance_pcs_and_mse(A, k=k, center=True)
    print("Overall MSE:", out["mse_overall"])

    out = spherical_flatten_reconstruct_and_mse(A, k=k)
    print("Overall MSE:", out["mse_overall"])


    A = rng.normal(size=(10, 10000))
    ks = [1, 2, 3, 4, 5, 6, 7, 8, 10]

    out = plot_mse_spherical_vs_pca(A, ks, eps=1e-12, center=True)
    print("ks:", out["ks"])
    print("mse_spherical:", out["mse_spherical"])
    print("mse_pca:", out["mse_pca"])
