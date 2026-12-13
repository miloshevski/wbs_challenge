"""Project learned node vectors without using any source or hidden labels."""
import numpy as np


def project_embeddings(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError('Expected a nonempty finite matrix of node embeddings')
    centered = vectors - vectors.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    axes = axes[:3].copy()
    # Fix the arbitrary SVD sign for stable axis orientation across reloads.
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    coordinates = np.zeros((len(vectors), 3))
    coordinates[:, :len(axes)] = centered @ axes.T
    variance = singular ** 2
    ratios = np.zeros(3)
    if variance.sum() > 0:
        ratios[:min(3, len(variance))] = variance[:3] / variance.sum()
    # Nearest neighbors use the ORIGINAL space, not the displayed projection.
    norms = np.sum(vectors * vectors, axis=1)
    distances = np.maximum(norms[:, None] + norms[None, :] - 2 * vectors @ vectors.T, 0)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :min(5, len(vectors) - 1)]
    return dict(coordinates=coordinates.tolist(), explained_variance_ratio=ratios.tolist(),
                retained_variance=float(ratios.sum()), dimensions=int(vectors.shape[1]),
                nearest=[[(int(j), float(np.sqrt(distances[i, j]))) for j in js]
                         for i, js in enumerate(nearest)])
