"""Mesh extraction and mesh-quality metrics (proposal: "Đánh giá chất lượng mesh 3D").

Meshes are compared vertex-to-mesh-vertex in mm; marching-cubes vertices lie ~1 voxel apart, so point
distances stand in for point-to-surface distances (error < half a voxel spacing).
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def mesh_from_volume(volume, level, spacing=(1.0, 1.0, 1.0), outside=None):
    """Marching cubes at `level`, padded by one voxel of `outside` so a mesh touching the box edge stays closed.

    Returns (vertices mm [N, 3], faces [M, 3]); empty arrays when the volume never crosses `level`.
    """
    volume = np.asarray(volume, dtype=np.float32)
    if outside is not None:
        volume = np.pad(volume, 1, constant_values=outside)
    if not volume.min() < level < volume.max():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    vertices, faces, _, _ = marching_cubes(volume, level=level, spacing=tuple(spacing))
    if outside is not None:
        vertices = vertices - np.asarray(spacing)
    return vertices.astype(np.float64), faces.astype(np.int64)


def taubin_smooth(vertices, faces, iterations=10, lam=0.5, mu=-0.53):
    """Taubin lambda|mu smoothing (umbrella operator): removes staircase steps without shrinking the mesh."""
    if len(faces) == 0:
        return vertices
    n = len(vertices)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adjacency = coo_matrix((np.ones(len(edges) * 2), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                           shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0  # duplicate edges summed above; keep each neighbour once
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    degree[degree == 0] = 1.0
    smoothed = vertices.copy()
    for _ in range(iterations):
        for factor in (lam, mu):
            smoothed = smoothed + factor * (adjacency @ smoothed / degree[:, None] - smoothed)
    return smoothed


def _vertex_areas(vertices, faces):
    """A third of the area of every face around each vertex (weights for area-based surface metrics)."""
    area = 0.5 * np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                         vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    weights = np.zeros(len(vertices))
    np.add.at(weights, faces.ravel(), np.repeat(area / 3.0, 3))
    return weights


def surface_metrics(pred, target, tolerances=(1.0, 2.0)):
    """Area-weighted surface Dice at each tolerance, ASSD, Chamfer, and HD95 between two (vertices, faces) meshes."""
    (pv, pf), (tv, tf) = pred, target
    d_pred = cKDTree(tv).query(pv)[0]   # every predicted vertex to the target surface
    d_target = cKDTree(pv).query(tv)[0]
    w_pred, w_target = _vertex_areas(pv, pf), _vertex_areas(tv, tf)
    total = w_pred.sum() + w_target.sum()
    row = {f"surface_dice_{tol:g}mm": float((w_pred[d_pred <= tol].sum() + w_target[d_target <= tol].sum()) / total)
           for tol in tolerances}
    row["assd"] = float(((w_pred * d_pred).sum() + (w_target * d_target).sum()) / total)
    row["chamfer"] = float(np.average(d_pred, weights=w_pred) + np.average(d_target, weights=w_target))
    row["hd95_surface"] = float(np.percentile(np.concatenate([d_pred, d_target]), 95))
    return row


def topology_metrics(vertices, faces):
    """Watertightness, connected components, enclosed volume (mm^3) and mean dihedral angle (degrees, lower = smoother)."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    face_of_edge = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, face_of_edge = edges[order], face_of_edge[order]
    _, starts, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    watertight = bool(np.all(counts == 2))

    n = len(vertices)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    used = np.zeros(n, dtype=bool)
    used[faces.ravel()] = True
    labels = connected_components(graph, directed=False)[1]
    components = len(np.unique(labels[used]))

    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    volume = float(abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0)

    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    manifold = starts[counts == 2]  # each such edge has exactly two faces, adjacent in the sorted order
    cosine = np.einsum("ij,ij->i", normals[face_of_edge[manifold]], normals[face_of_edge[manifold + 1]])
    dihedral = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).mean()) if len(cosine) else float("nan")
    return {"watertight": watertight, "components": components, "mesh_volume_mm3": volume,
            "dihedral_deg": dihedral, "vertices": n}
