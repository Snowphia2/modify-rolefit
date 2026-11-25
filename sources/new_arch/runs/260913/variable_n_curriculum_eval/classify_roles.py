"""基于可解释统计特征的 MultiWalker 窗口角色聚类基线。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

GROUPS = {
    "self": ("observations_self",),
    "radar": ("observations_radar",),
    "actions": ("actions",),
    "rewards": ("rewards",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="采集批次目录")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _stats(values: np.ndarray) -> np.ndarray:
    """对 [N,T,D] 窗口提取可解释时序统计量。"""
    if values.ndim == 2:
        values = values[:, :, None]
    delta = np.diff(values, axis=1)
    return np.concatenate(
        [
            values.mean(axis=1),
            values.std(axis=1),
            np.abs(values).mean(axis=1),
            np.sqrt(np.mean(values**2, axis=1)),
            np.abs(delta).mean(axis=1),
        ],
        axis=1,
    )


def _load(input_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]], list[str]]:
    arrays: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    sources: list[str] = []
    for h5_path in sorted(input_dir.glob("**/trajectory_windows.h5")):
        condition_dir = h5_path.parent
        meta_path = condition_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"缺少 metadata: {meta_path}")
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        samples = payload.get("samples", [])
        with h5py.File(h5_path, "r") as file:
            required = ["observations_self", "observations_radar", "actions", "rewards"]
            missing = [name for name in required if name not in file]
            if missing:
                raise KeyError(f"{h5_path} 缺少数据集: {missing}")
            n = file[required[0]].shape[0]
            if len(samples) != n:
                raise ValueError(f"{h5_path}: HDF5 样本数 {n} != metadata {len(samples)}")
            parts = [_stats(file[name][:].astype(np.float32)) for name in required]
            arrays.append(np.concatenate(parts, axis=1))
        metadata.extend(samples)
        sources.extend([str(h5_path)] * n)
    if not arrays:
        raise FileNotFoundError(f"{input_dir} 下没有 trajectory_windows.h5")
    return np.concatenate(arrays, axis=0), metadata, sources


def _standardize(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (features - mean) / scale, mean, scale


def _pca(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = features - features.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    ratio = variance / max(float(variance.sum()), 1e-12)
    cumulative = np.cumsum(ratio)
    count = min(32, vt.shape[0], max(1, int(np.searchsorted(cumulative, 0.95) + 1)))
    embedding = centered @ vt[:count].T
    return embedding, vt[:count], ratio[:count]


def _kmeans(data: np.ndarray, k: int, seed: int = 0, iterations: int = 100) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    centers = data[rng.choice(len(data), k, replace=False)].copy()
    for _ in range(iterations):
        distances = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        new_centers = centers.copy()
        for group in range(k):
            members = data[labels == group]
            if len(members):
                new_centers[group] = members.mean(axis=0)
            else:
                new_centers[group] = data[rng.integers(len(data))]
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    inertia = float(((data - centers[labels]) ** 2).sum())
    return labels, inertia


def _quality(data: np.ndarray, labels: np.ndarray, max_samples: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    indices = rng.choice(len(data), max_samples, replace=False) if len(data) > max_samples else np.arange(len(data))
    sample = data[indices]
    sample_labels = labels[indices]
    distances = np.sqrt(((sample[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2))
    silhouettes = []
    scatters = []
    centers = []
    for group in sorted(set(sample_labels.tolist())):
        members = sample[sample_labels == group]
        centers.append(members.mean(axis=0))
        scatters.append(np.mean(np.linalg.norm(members - centers[-1], axis=1)))
    for index, group in enumerate(sample_labels):
        same = sample_labels == group
        a = distances[index, same].sum() / max(int(same.sum()) - 1, 1)
        b = min(distances[index, sample_labels == other].mean() for other in set(sample_labels.tolist()) if other != group)
        silhouettes.append((b - a) / max(a, b, 1e-12))
    center_dist = np.sqrt(((np.asarray(centers)[:, None] - np.asarray(centers)[None, :]) ** 2).sum(axis=2))
    db = max((scatters[i] + scatters[j]) / max(center_dist[i, j], 1e-12) for i in range(len(centers)) for j in range(len(centers)) if i != j)
    return float(np.mean(silhouettes)), float(db)


def main() -> None:
    args = parse_args()
    if args.k_min < 2 or args.k_max < args.k_min:
        raise ValueError("K 范围必须满足 2 <= k_min <= k_max")
    features, metadata, sources = _load(args.input)
    standardized, mean, scale = _standardize(features)
    embedding, components, explained = _pca(standardized)
    metrics = []
    best_labels: np.ndarray | None = None
    best_k = args.k_min
    best_score = -np.inf
    for k in range(args.k_min, min(args.k_max, len(embedding) - 1) + 1):
        labels, inertia = min((_kmeans(embedding, k, seed) for seed in (0, 7, 42)), key=lambda item: item[1])
        silhouette, davies_bouldin = _quality(embedding, labels)
        metrics.append({"k": k, "inertia": inertia, "silhouette": silhouette, "davies_bouldin": davies_bouldin, "counts": np.bincount(labels, minlength=k).tolist()})
        if silhouette > best_score:
            best_score, best_k, best_labels = silhouette, k, labels
    if best_labels is None:
        raise ValueError("样本数量不足以进行聚类")
    output = args.output or args.input / "role_classification"
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "window_features.npy", features)
    np.save(output / "embeddings.npy", embedding)
    np.save(output / "pca_components.npy", components)
    np.save(output / "role_labels.npy", best_labels)
    (output / "window_labels.json").write_text(json.dumps([{"role_label": int(label), "source": source, **item} for label, source, item in zip(best_labels, sources, metadata)], ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "clustering_metrics.json").write_text(json.dumps({"selected_k": best_k, "metrics": metrics}, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"input": str(args.input), "samples": len(features), "feature_dim": features.shape[1], "embedding_dim": embedding.shape[1], "selected_k": best_k, "explained_variance_ratio": explained.tolist(), "feature_mean": mean.tolist(), "feature_scale": scale.tolist()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(features)} 个窗口，特征 {features.shape[1]} 维，PCA {embedding.shape[1]} 维，选择 K={best_k}")


if __name__ == "__main__":
    main()
