"""Bộ nạp dữ liệu và thuật toán cho mạng hai phía tàu–cảng (artifacts/bip/)."""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

BIP_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "bip"


def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(BIP_DIR / f"{name}.parquet")


def bip_available() -> bool:
    return (BIP_DIR / "nodes.parquet").exists()


@st.cache_data(show_spinner=False)
def load_bip(name: str) -> pd.DataFrame:
    return _read(name)


@st.cache_data(show_spinner=False)
def load_bip_summary() -> Dict:
    with open(BIP_DIR / "summary.json", encoding="utf-8") as f:
        return json.load(f)


def figure_path(name: str) -> Optional[str]:
    p = BIP_DIR / "figures" / name
    return str(p) if p.exists() else None


# ---------------------------------------------------------------- đồ thị hai phía (danh sách kề)
@st.cache_resource(show_spinner=False)
def bip_adjacency() -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    e = _read("edges")
    adj: Dict[str, List[str]] = {}
    for v, p in zip(e.vessel_id.values, e.port.values):
        adj.setdefault(v, []).append(p)
        adj.setdefault(p, []).append(v)
    n = _read("nodes")
    return adj, dict(zip(n.id, n.name))


def bfs_path(src: str, dst: str) -> List[str]:
    """Đường đi ngắn nhất (số bước) trên mạng hai phía."""
    adj, _ = bip_adjacency()
    if src not in adj or dst not in adj:
        return []
    prev = {src: None}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for w in adj[u]:
            if w not in prev:
                prev[w] = u
                q.append(w)
    if dst not in prev:
        return []
    path, x = [], dst
    while x is not None:
        path.append(x)
        x = prev[x]
    return path[::-1]


def ego(node: str, radius: int = 1, limit: int = 60) -> Tuple[List[str], List[Tuple[str, str]]]:
    adj, _ = bip_adjacency()
    seen, frontier = {node}, [node]
    for _ in range(radius):
        nxt = []
        for u in frontier:
            for w in sorted(adj.get(u, []), key=lambda z: -len(adj.get(z, [])))[:limit]:
                if w not in seen:
                    seen.add(w)
                    nxt.append(w)
        frontier = nxt
    edges = [(u, w) for u in seen for w in adj.get(u, []) if w in seen and u < w]
    return list(seen), edges


# ---------------------------------------------------------------- lan truyền IC / LT
@st.cache_resource(show_spinner=False)
def influence_matrix() -> Tuple[sp.csr_matrix, List[str]]:
    """Ma trận Weighted Cascade: B[u, v] = w_uv / s_v trên mạng chiếu cảng–cảng."""
    ports = _read("ports")
    e = _read("port_proj_edges")
    n = len(ports)
    A = sp.coo_matrix((e.w.values.astype(float), (e.u.values, e.v.values)), shape=(n, n))
    A = (A + A.T).tocsr()
    s = np.asarray(A.sum(0)).ravel()
    B = (A @ sp.diags(1.0 / np.maximum(s, 1e-12))).tocsr()
    return B, ports["id"].tolist()


def _ic_once(B: sp.csr_matrix, seeds: Iterable[int], rng: np.random.Generator, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    n = B.shape[0]
    active = np.zeros(n, bool)
    step = np.full(n, -1)
    seeds = list(seeds)
    active[seeds] = True
    step[seeds] = 0
    frontier, t = seeds, 0
    ip, ix, pr = B.indptr, B.indices, B.data
    while frontier:
        t += 1
        nxt = []
        for u in frontier:
            a, b = ip[u], ip[u + 1]
            hit = rng.random(b - a) < np.minimum(pr[a:b] * scale, 1.0)
            for v in ix[a:b][hit]:
                if not active[v]:
                    active[v] = True
                    step[v] = t
                    nxt.append(v)
        frontier = nxt
    return active, step


def _lt_once(B: sp.csr_matrix, seeds: Iterable[int], rng: np.random.Generator, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    n = B.shape[0]
    theta = rng.random(n)
    active = np.zeros(n, bool)
    step = np.full(n, -1)
    seeds = list(seeds)
    active[seeds] = True
    step[seeds] = 0
    acc = np.zeros(n)
    frontier, t = seeds, 0
    ip, ix, pr = B.indptr, B.indices, B.data
    while len(frontier):
        t += 1
        for u in frontier:
            a, b = ip[u], ip[u + 1]
            acc[ix[a:b]] += pr[a:b] * scale
        new = np.where((~active) & (acc >= theta))[0]
        active[new] = True
        step[new] = t
        frontier = list(new)
    return active, step


def simulate(seed_ids: List[str], model: str = "IC", runs: int = 100, scale: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Trả về bảng xác suất bị ảnh hưởng và bước trung bình của từng cảng; cột 'curve' trong attrs."""
    B, ports = influence_matrix()
    idx = {p: i for i, p in enumerate(ports)}
    seeds = [idx[s] for s in seed_ids if s in idx]
    rng = np.random.default_rng(seed)
    f = _ic_once if model == "IC" else _lt_once
    hits = np.zeros(len(ports))
    steps_sum = np.zeros(len(ports))
    sizes = []
    max_t = 0
    curves = []
    for _ in range(runs):
        act, st_ = f(B, seeds, rng, scale)
        hits += act
        steps_sum += np.where(act, st_, 0)
        sizes.append(int(act.sum()))
        t = int(st_.max())
        max_t = max(max_t, t)
        curves.append(np.bincount(st_[st_ >= 0], minlength=1))
    curve = np.zeros(max_t + 1)
    for c in curves:
        curve[: len(c)] += c
    curve = np.cumsum(curve / runs)
    out = pd.DataFrame({"id": ports, "prob": hits / runs,
                        "mean_step": np.where(hits > 0, steps_sum / np.maximum(hits, 1), np.nan)})
    out.attrs["sizes"] = sizes
    out.attrs["curve"] = curve.tolist()
    return out


# ---------------------------------------------------------------- gợi ý
@st.cache_resource(show_spinner=False)
def item_similarity() -> Tuple[np.ndarray, List[str], Dict[str, int], sp.csr_matrix, List[str]]:
    e = _read("edges")
    ports = _read("ports")["id"].tolist()
    pid = {p: i for i, p in enumerate(ports)}
    vessels = sorted(e.vessel_id.unique())
    vid = {v: i for i, v in enumerate(vessels)}
    X = sp.csr_matrix((np.ones(len(e)), (e.vessel_id.map(vid), e.port.map(pid))), shape=(len(vessels), len(ports)))
    kp = np.asarray(X.sum(0)).ravel()
    Pn = X @ sp.diags(1 / np.sqrt(np.maximum(kp, 1)))
    S = (Pn.T @ Pn).toarray()
    np.fill_diagonal(S, 0)
    return S, ports, vid, X, vessels


def recommend_for_ports(visited: List[str], k: int = 10) -> pd.DataFrame:
    """Gợi ý cảng cho một 'tàu giả định' đã ghé danh sách cảng visited (ItemCF cosine)."""
    S, ports, _, _, _ = item_similarity()
    pid = {p: i for i, p in enumerate(ports)}
    idx = [pid[p] for p in visited if p in pid]
    if not idx:
        return pd.DataFrame(columns=["port", "score"])
    sc = S[idx].sum(0)
    sc[idx] = -np.inf
    top = np.argsort(-sc)[:k]
    return pd.DataFrame({"port": [ports[i] for i in top], "score": sc[top]})
