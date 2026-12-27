"""Unsupervised table statistics autoencoder (ARCHITECTURE.md §2.1).

[VERIFY-2024]: Uses table statistics only (never query runtimes).
Per table: 32-d vector:
  - log1p(rows), log1p(bytes), column_count
  - mean/max of log1p(ndv_ratio) and null_ratio (4 values)
  - 25 padded equi-width histogram bins averaged over numeric columns
Autoencoder: 32 -> 16 -> 8 -> 16 -> 32 (MSE, 200 epochs, Adam 1e-3).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from bd04.common.seed import set_seed

RAW_DATA_DIM = 32
DATA_EMB_DIM = 8
HIST_BINS = 25


class TableAutoencoder(nn.Module):
    """Symmetric MLP autoencoder: 32 -> 16 -> 8 -> 16 -> 32."""

    def __init__(self, dims: Iterable[int] = (32, 16, 8)) -> None:
        super().__init__()
        d = list(dims)
        if len(d) != 3:
            raise ValueError(f"Expected 3 dims [in, hidden, latent], got {d}")
        in_dim, hid_dim, lat_dim = d
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, lat_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(lat_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def extract_table_raw_features(parquet_root: Path, dataset: str, sf: int) -> dict[str, np.ndarray]:
    """Compute 32-d raw feature vector per table using DuckDB over Parquet files."""
    import duckdb

    ds_dir = parquet_root / dataset / f"sf{sf}"
    if not ds_dir.exists():
        raise FileNotFoundError(f"Parquet directory not found: {ds_dir}")

    con = duckdb.connect(":memory:")
    features: dict[str, np.ndarray] = {}

    for tbl_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
        tbl = tbl_dir.name.lower()
        parquet_files = sorted(tbl_dir.glob("*.parquet"))
        if not parquet_files:
            continue
        byte_size = sum(f.stat().st_size for f in parquet_files)
        glob_path = (tbl_dir / "*.parquet").as_posix()

        row_count = int(con.execute(f"SELECT COUNT(*) FROM '{glob_path}'").fetchone()[0])
        desc = con.execute(f"DESCRIBE SELECT * FROM '{glob_path}'").fetchall()
        col_count = len(desc)

        ndv_ratios: list[float] = []
        null_ratios: list[float] = []
        numeric_hists: list[np.ndarray] = []

        for col_name, col_type, *_ in desc:
            q_col = '"' + col_name.replace('"', '""') + '"'
            ndv, non_null = con.execute(
                f"SELECT COUNT(DISTINCT {q_col}), COUNT({q_col}) FROM '{glob_path}'"
            ).fetchone()
            denom = max(row_count, 1)
            ndv_ratios.append(float(np.log1p(ndv / denom)))
            null_ratios.append(float((row_count - non_null) / denom))

            ct = col_type.upper()
            if any(k in ct for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "REAL")):
                mn, mx = con.execute(
                    f"SELECT MIN(CAST({q_col} AS DOUBLE)), MAX(CAST({q_col} AS DOUBLE)) FROM '{glob_path}'"
                ).fetchone()
                if mn is not None and mx is not None and mx > mn:
                    hist_rows = con.execute(
                        f"""
                        SELECT LEAST(FLOOR((CAST({q_col} AS DOUBLE) - {mn}) / ({mx} - {mn}) * {HIST_BINS}), {HIST_BINS - 1})::INT AS b,
                               COUNT(*) AS c
                        FROM '{glob_path}'
                        WHERE {q_col} IS NOT NULL
                        GROUP BY b
                        """
                    ).fetchall()
                    h = np.zeros((HIST_BINS,), dtype=np.float32)
                    for b_idx, cnt in hist_rows:
                        if 0 <= int(b_idx) < HIST_BINS:
                            h[int(b_idx)] = float(cnt) / max(non_null, 1)
                    numeric_hists.append(h)

        vec = np.zeros((RAW_DATA_DIM,), dtype=np.float32)
        vec[0] = float(np.log1p(row_count))
        vec[1] = float(np.log1p(byte_size))
        vec[2] = float(np.log1p(col_count))
        vec[3] = float(np.mean(ndv_ratios)) if ndv_ratios else 0.0
        vec[4] = float(np.max(ndv_ratios)) if ndv_ratios else 0.0
        vec[5] = float(np.mean(null_ratios)) if null_ratios else 0.0
        vec[6] = float(np.max(null_ratios)) if null_ratios else 0.0
        if numeric_hists:
            vec[7:32] = np.mean(np.stack(numeric_hists, axis=0), axis=0)
        features[tbl] = vec

    con.close()
    return features


def train_data_ae(
    table_vectors: dict[str, np.ndarray],
    *,
    dims: Iterable[int] = (32, 16, 8),
    epochs: int = 200,
    lr: float = 1e-3,
    seed: int = 2026,
) -> tuple[TableAutoencoder, dict[str, np.ndarray]]:
    """Train the table autoencoder and return (model, table_name -> 8-d embedding)."""
    if not table_vectors:
        raise ValueError("table_vectors must be non-empty")
    set_seed(seed)
    names = sorted(table_vectors.keys())
    mat = np.stack([table_vectors[n] for n in names], axis=0).astype(np.float32)
    x = torch.from_numpy(mat)

    ae = TableAutoencoder(dims=dims)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    ae.train()
    for _ in range(epochs):
        opt.zero_grad()
        recon, _ = ae(x)
        loss = loss_fn(recon, x)
        loss.backward()
        opt.step()

    ae.eval()
    with torch.no_grad():
        _, z = ae(x)
    emb_np = z.numpy().astype(np.float32)
    embeddings = {name: emb_np[i] for i, name in enumerate(names)}
    return ae, embeddings


def save_data_ae(ae: TableAutoencoder, embeddings: dict[str, np.ndarray], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": ae.state_dict(),
            "embeddings": {k: torch.from_numpy(v) for k, v in embeddings.items()},
        },
        p,
    )


def load_data_ae(path: str | Path, dims: Iterable[int] = (32, 16, 8)) -> tuple[TableAutoencoder, dict[str, np.ndarray]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ae = TableAutoencoder(dims=dims)
    ae.load_state_dict(ckpt["state_dict"])
    ae.eval()
    embeddings = {k: v.numpy().astype(np.float32) for k, v in ckpt["embeddings"].items()}
    return ae, embeddings
