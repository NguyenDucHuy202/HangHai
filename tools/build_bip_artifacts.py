"""Đóng gói output của notebook bipartite + notebook phân tích đầy đủ thành artifacts/bip/*.parquet cho app.

Cách dùng:
    python tools/build_bip_artifacts.py <thư_mục_bip_out> <thư_mục_sna_out>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "bip"


def main(bip_dir: str, sna_dir: str) -> None:
    bip, sna = Path(bip_dir), Path(sna_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(bip / "bip_nodes.csv", index_col=0)
    edges = pd.read_csv(bip / "bip_edges.csv")
    met = pd.read_csv(sna / "metrics_bipartite_nodes.csv")
    met = met.merge(nodes[["vtype", "flag", "lat", "lon"]], left_on="id", right_index=True, how="left")
    met["is_vn"] = met["is_vn"].astype(str).str.lower().eq("true")
    met["name"] = met["name"].fillna(met["id"]).astype(str)
    met.to_parquet(OUT / "nodes.parquet", index=False)

    edges[["vessel_id", "port", "weight"]].to_parquet(OUT / "edges.parquet", index=False)

    proj = pd.read_csv(sna / "metrics_port_projection.csv")
    proj["is_vn"] = proj["is_vn"].astype(str).str.lower().eq("true")
    proj.to_parquet(OUT / "ports.parquet", index=False)

    # Mạng chiếu cảng–cảng đầy đủ (Newman) để mô phỏng lan truyền trực tiếp trong app
    ports = proj["id"].tolist()
    pid = {p: i for i, p in enumerate(ports)}
    vessels = sorted(edges.vessel_id.unique())
    vid = {v: i for i, v in enumerate(vessels)}
    X = sp.csr_matrix((np.ones(len(edges)), (edges.vessel_id.map(vid), edges.port.map(pid))),
                      shape=(len(vessels), len(ports)))
    kv = np.asarray(X.sum(1)).ravel()
    P = (X.T @ sp.diags(1.0 / np.maximum(kv - 1, 1)) @ X).tocoo()
    m = (P.row < P.col) & (P.data > 0)
    pd.DataFrame({"u": P.row[m].astype("int32"), "v": P.col[m].astype("int32"),
                  "w": P.data[m].astype("float32")}).to_parquet(OUT / "port_proj_edges.parquet", index=False)

    for name in ["community_compare", "community_profile_leiden", "influence_ic_lt", "influence_single_port",
                 "influence_from_vn_top10", "recommend_eval", "recommend_top10_all_vessels",
                 "similar_ports_top10", "robustness", "components", "metrics_port_spearman"]:
        df = pd.read_csv(sna / f"{name}.csv")
        for c in df.columns:
            if df[c].dtype == object and set(df[c].dropna().astype(str).str.lower().unique()) <= {"true", "false"}:
                df[c] = df[c].astype(str).str.lower().eq("true")
        df.to_parquet(OUT / f"{name}.parquet", index=False)

    shutil.copy(sna / "summary_full.json", OUT / "summary.json")
    lp = bip / "bip_linkpred_eval.csv"
    if lp.exists():
        pd.read_csv(lp).to_parquet(OUT / "linkpred_eval.parquet", index=False)
    figs = OUT / "figures"
    figs.mkdir(exist_ok=True)
    for f in list((sna / "figures").glob("*.png")) + list((bip / "figures").glob("*.png")):
        shutil.copy(f, figs / f.name)
    print("Đã ghi", OUT, sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
