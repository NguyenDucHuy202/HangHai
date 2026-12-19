# -*- coding: utf-8 -*-
"""
HẢI ĐỒ SỐ – PHÂN TÍCH ĐẦY ĐỦ MẠNG HAI PHÍA TÀU–CẢNG (5K–10K node)
Đầu vào : thư mục bip_out/ (bip_edges.csv, bip_nodes.csv, bip_communities.csv) – output của notebook bipartite
Đầu ra  : sna_out/ (CSV, JSON tóm tắt, GEXF cho Gephi, hình PNG) + sna_full_output.zip
Nội dung: 1) Độ đo node   2) Đường đi   3) Thành phần liên thông & độ bền
          4) Cộng đồng (4 thuật toán)   5) Lan truyền IC/LT + chọn seed CELF   6) Gợi ý cảng cho tàu
"""
import os, glob, json, time, math, random, shutil, sys
import numpy as np, pandas as pd, networkx as nx, igraph as ig
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
rng = np.random.default_rng(SEED); random.seed(SEED)
T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ 0. đọc dữ liệu
def find_dir():
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        return sys.argv[1]
    for root in ["/kaggle/input", "/kaggle/working", "."]:
        hits = glob.glob(os.path.join(root, "**", "bip_edges.csv"), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    zips = glob.glob("/kaggle/input/**/hanghai_bipartite_output.zip", recursive=True)
    if zips:
        shutil.unpack_archive(zips[0], "/kaggle/working/_bip")
        return os.path.dirname(glob.glob("/kaggle/working/_bip/**/bip_edges.csv", recursive=True)[0])
    raise FileNotFoundError("Không thấy bip_edges.csv – hãy Add Input output của notebook bipartite")

IN = find_dir()
OUT = "/kaggle/working/sna_out" if os.path.isdir("/kaggle/working") else "sna_out"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
log("Đọc dữ liệu từ", IN)

E = pd.read_csv(os.path.join(IN, "bip_edges.csv"))
N = pd.read_csv(os.path.join(IN, "bip_nodes.csv"), index_col=0)
COMM0 = pd.read_csv(os.path.join(IN, "bip_communities.csv"), index_col=0)["community"]
N.index.name = "id"
vessels = sorted(E.vessel_id.unique()); ports = sorted(E.port.unique())
vid = {v: i for i, v in enumerate(vessels)}; pid = {p: i for i, p in enumerate(ports)}
nV, nP = len(vessels), len(ports)
pname = N.loc[ports, "name"].fillna(pd.Series(ports, index=ports)).to_dict()
piso = N.loc[ports, "iso3"].to_dict()
pvn = N.loc[ports, "is_vn"].astype(str).str.lower().eq("true").to_dict()
summary = {"input": {"edges": int(len(E)), "vessels": nV, "ports": nP, "nodes": nV + nP,
                     "vn_ports": int(sum(pvn.values()))}}
log(f"{nV} tàu + {nP} cảng = {nV+nP} node · {len(E)} cạnh")

# ma trận hai phía X (tàu × cảng), trọng số = số lượt ghé
X = sp.csr_matrix((E.weight.values.astype(float), (E.vessel_id.map(vid).values, E.port.map(pid).values)), shape=(nV, nP))
Xb = (X > 0).astype(float).tocsr()

# đồ thị hai phía (igraph): 0..nV-1 là tàu, nV.. là cảng
names = vessels + ports
gB = ig.Graph(n=nV + nP, edges=list(zip(E.vessel_id.map(vid).values, E.port.map(pid).values + nV)))
gB.vs["name"] = names
gB.vs["type"] = [False] * nV + [True] * nP
gB.es["weight"] = E.weight.values.astype(float).tolist()

# mạng chiếu cảng–cảng (Newman): w_pq = Σ_v x_vp x_vq / (k_v - 1)
kv = np.asarray(Xb.sum(1)).ravel()
Wv = sp.diags(1.0 / np.maximum(kv - 1, 1))
P = (Xb.T @ Wv @ Xb).tocoo()
mask = P.row < P.col
PE = pd.DataFrame({"u": P.row[mask], "v": P.col[mask], "w": P.data[mask]})
PE = PE[PE.w > 0]
gP = ig.Graph(n=nP, edges=list(zip(PE.u, PE.v)))
gP.vs["name"] = ports
gP.es["weight"] = PE.w.tolist()
gP.es["dist"] = (1.0 / PE.w).tolist()
log(f"Mạng chiếu cảng–cảng: {gP.vcount()} node · {gP.ecount()} cạnh")

# ------------------------------------------------------------------ 1. ĐỘ ĐO NODE
log("1. Độ đo node trên mạng hai phía")
deg = np.array(gB.degree())
strength = np.array(gB.strength(weights="weight"))
pr = np.array(gB.pagerank(weights="weight"))
eig = np.array(gB.eigenvector_centrality(scale=True, weights="weight"))
close = np.array(gB.closeness(normalized=True))
_memb = np.array(gB.connected_components().membership); _g = np.bincount(_memb).argmax()
close[_memb != _g] = 0.0      # chỉ tính closeness trong thành phần lớn nhất (tránh thành phần nhỏ đạt 1.0)
harm = np.array(gB.harmonic_centrality(normalized=True))
btw = np.array(gB.betweenness(directed=False))
btw = btw / ((gB.vcount() - 1) * (gB.vcount() - 2) / 2)
core = np.array(gB.coreness())
hub_auth = gB.hub_score(weights="weight")
# clustering hai phía (Latapy): hệ số "chồng lấn" láng giềng – dùng networkx
Gnx = nx.Graph(); Gnx.add_nodes_from(range(nV), bipartite=0); Gnx.add_nodes_from(range(nV, nV + nP), bipartite=1)
Gnx.add_edges_from(gB.get_edgelist())
bclust = nx.bipartite.clustering(Gnx, mode="dot")
bclust = np.array([bclust[i] for i in range(nV + nP)])

NB = pd.DataFrame({"id": names, "kind": ["vessel"] * nV + ["port"] * nP,
                   "name": [N.loc[x, "name"] if x in N.index else x for x in names],
                   "iso3": [piso.get(x, "") for x in names],
                   "is_vn": [pvn.get(x, False) for x in names],
                   "degree": deg, "strength": strength, "pagerank": pr, "eigenvector": eig,
                   "closeness": close, "harmonic": harm, "betweenness": btw, "coreness": core,
                   "hits": hub_auth, "bip_clustering": bclust,
                   "community": [int(COMM0.get(x, -1)) for x in names]})
NB.to_csv(os.path.join(OUT, "metrics_bipartite_nodes.csv"), index=False, encoding="utf-8-sig")

# Spearman giữa các độ đo của cảng
cols = ["degree", "strength", "pagerank", "eigenvector", "closeness", "betweenness", "coreness"]
corr = NB[NB.kind == "port"][cols].corr(method="spearman").round(3)
corr.to_csv(os.path.join(OUT, "metrics_port_spearman.csv"), encoding="utf-8-sig")

log("1b. Độ đo trên mạng chiếu cảng–cảng")
pdeg = np.array(gP.degree()); pstr = np.array(gP.strength(weights="weight"))
ppr = np.array(gP.pagerank(weights="weight"))
peig = np.array(gP.eigenvector_centrality(scale=True, weights="weight"))
pclo = np.array(gP.closeness(weights="dist", normalized=True))
_pm = np.array(gP.connected_components().membership); pclo[_pm != np.bincount(_pm).argmax()] = 0.0
pbtw = np.array(gP.betweenness(weights="dist")); pbtw = pbtw / ((nP - 1) * (nP - 2) / 2)
pcl = np.array(gP.transitivity_local_undirected(mode="zero"))
pcl_w = np.array(gP.transitivity_local_undirected(mode="zero", weights="weight"))
pcore = np.array(gP.coreness())
pcon = np.array(gP.constraint(weights="weight"))
NP_ = pd.DataFrame({"id": ports, "name": [pname[p] for p in ports], "iso3": [piso[p] for p in ports],
                    "is_vn": [pvn[p] for p in ports], "lat": N.loc[ports, "lat"].values, "lon": N.loc[ports, "lon"].values,
                    "degree": pdeg, "strength": pstr, "pagerank": ppr, "eigenvector": peig, "closeness": pclo,
                    "betweenness": pbtw, "clustering": pcl, "clustering_w": pcl_w, "coreness": pcore,
                    "burt_constraint": pcon})

# ------------------------------------------------------------------ 2. ĐƯỜNG ĐI
log("2. Phân tích đường đi")
lccB = gB.connected_components().giant()
diamB = lccB.diameter(directed=False, unconn=False)
plB = lccB.average_path_length(directed=False)
hB = lccB.path_length_hist(directed=False)
hist_B = {int(b[0]): int(c) for b, c in zip(hB.bins(), [x[2] for x in hB.bins()])} if False else \
         {int(s): int(c) for s, e, c in hB.bins()}
lccP = gP.connected_components().giant()
diamP = lccP.diameter(directed=False)
plP = lccP.average_path_length(directed=False)
hist_P = {int(s): int(c) for s, e, c in lccP.path_length_hist(directed=False).bins()}
effP = gP.transitivity_undirected()
# small-world: so sánh với đồ thị ngẫu nhiên G(n,m) cùng kích thước
Cr, Lr = [], []
for s in range(5):
    R = ig.Graph.Erdos_Renyi(n=gP.vcount(), m=gP.ecount())
    Cr.append(R.transitivity_avglocal_undirected(mode="zero")); Lr.append(R.connected_components().giant().average_path_length())
C_p = float(np.mean(pcl)); sigma = (C_p / np.mean(Cr)) / (plP / np.mean(Lr))
# đường đi tiêu biểu (cảng→cảng qua tàu chung) trên mạng hai phía
def bip_path(a, b):
    i, j = nV + pid[a], nV + pid[b]
    sp_ = gB.get_shortest_paths(i, to=j, output="vpath")[0]
    return [names[k] for k in sp_]
examples = []
for a, b in [("P:VNM:PHU MY", "P:CHN:NINGBO"), ("P:VNM:HAI PHONG", "P:MYS:PORT KLANG"),
             ("P:VNM:HOCHIMINH", "P:CHN:SHANG HAI"), ("P:VNM:DUNG QUAT", "P:TWN:KAOHSIUNG")]:
    if a in pid and b in pid:
        path = bip_path(a, b)
        examples.append({"from": a, "to": b, "hops": len(path) - 1,
                         "path": " → ".join(N.loc[x, "name"] if x in N.index else x for x in path)})
# đường ngắn nhất có trọng số trên mạng chiếu (khoảng cách = 1/w)
wpaths = []
for a, b in [("P:VNM:PHU MY", "P:CHN:NINGBO"), ("P:VNM:HAI PHONG", "P:MYS:PORT KLANG")]:
    if a in pid and b in pid:
        vp = gP.get_shortest_paths(pid[a], to=pid[b], weights="dist", output="vpath")[0]
        wpaths.append({"from": a, "to": b, "path": " → ".join(pname[ports[k]] for k in vp)})
summary["paths"] = {"bip_lcc_nodes": lccB.vcount(), "bip_diameter": int(diamB), "bip_apl": round(plB, 3),
                    "bip_hist": hist_B, "port_lcc_nodes": lccP.vcount(), "port_diameter": int(diamP),
                    "port_apl": round(plP, 3), "port_hist": hist_P, "port_transitivity": round(effP, 4),
                    "port_avg_clustering": round(C_p, 4), "rand_clustering": round(float(np.mean(Cr)), 4),
                    "rand_apl": round(float(np.mean(Lr)), 3), "small_world_sigma": round(float(sigma), 2),
                    "bip_examples": examples, "weighted_examples": wpaths}
log(f"   hai phía: đường kính {diamB}, APL {plB:.3f} · cảng–cảng: đường kính {diamP}, APL {plP:.3f}, σ={sigma:.2f}")

# ------------------------------------------------------------------ 3. THÀNH PHẦN LIÊN THÔNG & ĐỘ BỀN
log("3. Thành phần liên thông & độ bền")
compB = gB.connected_components(); sizes = sorted(compB.sizes(), reverse=True)
comp_tab = []
for ci, members in enumerate(sorted(compB, key=len, reverse=True)):
    comp_tab.append({"component": ci, "size": len(members),
                     "vessels": sum(1 for m in members if m < nV), "ports": sum(1 for m in members if m >= nV),
                     "ports_list": "; ".join(names[m] for m in members if m >= nV)[:300]})
pd.DataFrame(comp_tab).to_csv(os.path.join(OUT, "components.csv"), index=False, encoding="utf-8-sig")
art = gB.articulation_points()
art_ports = [names[a] for a in art if a >= nV]
bridges = gB.bridges()
kcore_dist = pd.Series(core).value_counts().sort_index()
pcore_max = int(pcore.max())
inner = [pname[ports[i]] for i in np.where(pcore == pcore_max)[0]]
# độ bền: gỡ cảng theo bậc / betweenness / ngẫu nhiên → tỷ lệ LCC
def robustness(order, steps=40, frac=0.2):
    k_list = np.linspace(0, int(frac * nP), steps).astype(int)
    out = []
    for k in k_list:
        rm = set(order[:k])
        keep = [i for i in range(gB.vcount()) if i not in rm]
        g = gB.induced_subgraph(keep)
        out.append(max(g.connected_components().sizes()) / gB.vcount())
    return k_list / nP, out
port_idx = np.arange(nV, nV + nP)
orders = {"Bậc cao trước": port_idx[np.argsort(-deg[port_idx])],
          "Betweenness cao trước": port_idx[np.argsort(-btw[port_idx])],
          "Ngẫu nhiên": rng.permutation(port_idx)}
rob = {k: robustness(list(v)) for k, v in orders.items()}
pd.DataFrame({"frac_ports_removed": rob["Ngẫu nhiên"][0], **{k: v[1] for k, v in rob.items()}}).to_csv(
    os.path.join(OUT, "robustness.csv"), index=False, encoding="utf-8-sig")
summary["components"] = {"n_components": len(sizes), "sizes": sizes[:10], "lcc_frac": round(sizes[0] / gB.vcount(), 4),
                         "articulation_points": len(art), "articulation_ports": len(art_ports),
                         "top_articulation_ports": [N.loc[a, "name"] for a in
                                                    sorted(art_ports, key=lambda a: -deg[nV + pid[a]])[:10]],
                         "bridges": len(bridges), "max_coreness_bip": int(core.max()),
                         "port_proj_max_coreness": pcore_max, "port_proj_inner_core_size": len(inner),
                         "port_proj_inner_core_sample": inner[:15]}
for k, (x, y) in rob.items():
    half = next((xi for xi, yi in zip(x, y) if yi < 0.5), None)
    summary["components"][f"robust_{k}"] = {"lcc_after_20pct": round(y[-1], 3),
                                            "frac_to_half": None if half is None else round(float(half), 3)}

# ------------------------------------------------------------------ 4. CỘNG ĐỒNG
log("4. Phát hiện cộng đồng (4 thuật toán)")
import leidenalg
parts = {}
parts["Louvain"] = gB.community_multilevel(weights="weight", return_levels=False)
random.seed(SEED)
parts["Leiden"] = leidenalg.find_partition(gB, leidenalg.ModularityVertexPartition, weights="weight", seed=SEED)
parts["Label Propagation"] = gB.community_label_propagation(weights="weight")
parts["Infomap"] = gB.community_infomap(edge_weights="weight", trials=3)
# barber modularity (đặc thù hai phía) cho Louvain
def barber_Q(memb):
    m = X.sum(); memb = np.asarray(memb)
    cv, cp = memb[:nV], memb[nV:]
    kv_ = np.asarray(X.sum(1)).ravel(); kp_ = np.asarray(X.sum(0)).ravel()
    Xc = X.tocoo(); same = cv[Xc.row] == cp[Xc.col]
    obs = Xc.data[same].sum() / m
    exp = 0.0
    for c in np.unique(memb):
        exp += kv_[cv == c].sum() * kp_[cp == c].sum()
    return obs - exp / m ** 2
ctab = []
from sklearn.metrics import normalized_mutual_info_score as NMI
ref = np.array(parts["Leiden"].membership)
for k, p in parts.items():
    memb = np.array(p.membership)
    ctab.append({"algorithm": k, "communities": int(len(set(memb))),
                 "modularity": round(gB.modularity(memb, weights="weight"), 4),
                 "barber_Q": round(float(barber_Q(memb)), 4),
                 "largest": int(np.bincount(memb).max()), "NMI_vs_Leiden": round(NMI(ref, memb), 3)})
ctab = pd.DataFrame(ctab); ctab.to_csv(os.path.join(OUT, "community_compare.csv"), index=False, encoding="utf-8-sig")
NB["leiden"] = ref
# hồ sơ cộng đồng Leiden
prof = []
for c in np.unique(ref):
    mem = np.where(ref == c)[0]; pm = [names[i] for i in mem if i >= nV]; vm = mem[mem < nV]
    top = sorted(pm, key=lambda x: -deg[nV + pid[x]])[:5]
    iso = pd.Series([piso[x] for x in pm]).value_counts().head(4)
    prof.append({"community": int(c), "vessels": len(vm), "ports": len(pm),
                 "vn_ports": sum(pvn[x] for x in pm),
                 "countries": ", ".join(f"{a}({b})" for a, b in iso.items()),
                 "top_ports": ", ".join(N.loc[x, "name"] for x in top)})
prof = pd.DataFrame(prof).sort_values("ports", ascending=False)
prof.to_csv(os.path.join(OUT, "community_profile_leiden.csv"), index=False, encoding="utf-8-sig")
summary["communities"] = ctab.to_dict("records")
log(ctab.to_string(index=False))

# ------------------------------------------------------------------ 5. LAN TRUYỀN ẢNH HƯỞNG (IC / LT)
log("5. Lan truyền ảnh hưởng trên mạng chiếu cảng–cảng")
# Weighted Cascade: xác suất u→v = w_uv / strength(v)  (IC);  trọng số LT b_uv = w_uv / strength(v)
A = sp.coo_matrix((PE.w.values, (PE.u.values, PE.v.values)), shape=(nP, nP))
A = (A + A.T).tocsr()
sv = np.asarray(A.sum(0)).ravel()
Bm = (A @ sp.diags(1.0 / np.maximum(sv, 1e-12))).tocsr()      # Bm[u,v] = w_uv / s_v
indptr, indices, probs = Bm.indptr, Bm.indices, Bm.data

def ic_once(seeds, r):
    active = np.zeros(nP, bool); active[list(seeds)] = True
    frontier = list(seeds)
    while frontier:
        nxt = []
        for u in frontier:
            a, b = indptr[u], indptr[u + 1]
            nb = indices[a:b]; hit = r.random(b - a) < probs[a:b]
            for v in nb[hit]:
                if not active[v]:
                    active[v] = True; nxt.append(v)
        frontier = nxt
    return active

def lt_once(seeds, r):
    theta = r.random(nP)
    active = np.zeros(nP, bool); active[list(seeds)] = True
    acc = np.zeros(nP); frontier = list(seeds)
    while frontier:
        for u in frontier:
            a, b = indptr[u], indptr[u + 1]
            acc[indices[a:b]] += probs[a:b]
        new = np.where((~active) & (acc >= theta))[0]
        active[new] = True; frontier = list(new)
    return active

def spread(seeds, model="IC", R=200, seed=0):
    r = np.random.default_rng(seed); f = ic_once if model == "IC" else lt_once
    return float(np.mean([f(seeds, r).sum() for _ in range(R)]))

t = time.time(); spread([int(np.argmax(ppr))], "IC", 20); t_ic = (time.time() - t) / 20
log(f"   1 lần mô phỏng IC ≈ {t_ic*1000:.1f} ms")

def celf(model, k, cand, R):
    gains = sorted(((spread([c], model, R, seed=1), c) for c in cand), reverse=True)
    S, cur = [gains[0][1]], gains[0][0]; gains = [[g, c, 1] for g, c in gains[1:]]
    while len(S) < k:
        gains.sort(reverse=True)
        g, c, it = gains[0]
        if it == len(S):
            S.append(c); cur += g; gains.pop(0)
        else:
            gains[0] = [spread(S + [c], model, R, seed=1) - cur, c, len(S)]
    return S

K = 20; KS = [1, 2, 5, 10, 15, 20]
R_SEL = 40 if t_ic > 0.01 else 80
R_EVAL = 200
cand = list(np.argsort(-pstr)[:120])
strategies = {
    "Bậc (degree)": list(np.argsort(-pdeg)[:K]),
    "PageRank": list(np.argsort(-ppr)[:K]),
    "Betweenness": list(np.argsort(-pbtw)[:K]),
    "Ngẫu nhiên": list(rng.choice(nP, K, replace=False)),
}
inf_rows = []
for model in ["IC", "LT"]:
    strat = dict(strategies)
    log(f"   CELF greedy ({model}) trên {len(cand)} ứng viên, R={R_SEL}")
    strat["CELF greedy"] = celf(model, K, cand, R_SEL)
    for sname, seeds in strat.items():
        for k in KS:
            inf_rows.append({"model": model, "strategy": sname, "k": k,
                             "spread": spread(seeds[:k], model, R_EVAL, seed=7),
                             "seeds": "; ".join(pname[ports[i]] for i in seeds[:k])})
    log(f"   {model} xong")
INF = pd.DataFrame(inf_rows); INF["spread_pct"] = (INF.spread / nP * 100).round(2)
INF.to_csv(os.path.join(OUT, "influence_ic_lt.csv"), index=False, encoding="utf-8-sig")
# ảnh hưởng đơn lẻ của từng cảng (top 150 theo strength) + kịch bản xuất phát từ cảng VN
single = []
for i in list(np.argsort(-pstr)[:150]):
    single.append({"port": ports[i], "name": pname[ports[i]], "iso3": piso[ports[i]], "is_vn": pvn[ports[i]],
                   "IC_spread": spread([i], "IC", 100, seed=3), "LT_spread": spread([i], "LT", 100, seed=3)})
SING = pd.DataFrame(single).sort_values("IC_spread", ascending=False)
SING.to_csv(os.path.join(OUT, "influence_single_port.csv"), index=False, encoding="utf-8-sig")
vn_idx = [pid[p] for p in ports if pvn[p]]
vn_top = sorted(vn_idx, key=lambda i: -ppr[i])[:10]
r = np.random.default_rng(11); hit = np.zeros(nP)
for _ in range(300):
    hit += ic_once(vn_top, r)
hit /= 300
VNS = pd.DataFrame({"port": ports, "name": [pname[p] for p in ports], "iso3": [piso[p] for p in ports],
                    "is_vn": [pvn[p] for p in ports], "prob_reached": hit}).sort_values("prob_reached", ascending=False)
VNS.to_csv(os.path.join(OUT, "influence_from_vn_top10.csv"), index=False, encoding="utf-8-sig")
foreign = VNS[~VNS.is_vn]
summary["influence"] = {
    "model_note": "Weighted Cascade trên mạng chiếu cảng–cảng: p(u→v)=w_uv/s_v; LT ngưỡng ngẫu nhiên U(0,1)",
    "ms_per_ic_run": round(t_ic * 1000, 1), "R_select": R_SEL, "R_eval": R_EVAL,
    "table_k10": INF[INF.k == 10][["model", "strategy", "spread", "spread_pct"]].to_dict("records"),
    "celf_seeds_IC": INF[(INF.model == "IC") & (INF.strategy == "CELF greedy") & (INF.k == 10)].seeds.iloc[0],
    "top_single_IC": SING.head(10)[["name", "IC_spread", "LT_spread"]].round(1).to_dict("records"),
    "vn_seeds": [pname[ports[i]] for i in vn_top],
    "vn_expected_reach": round(float(hit.sum()), 1),
    "vn_expected_reach_foreign": round(float(foreign.prob_reached.sum()), 1),
    "vn_top_foreign_reached": foreign.head(10)[["name", "prob_reached"]].round(3).to_dict("records")}

# ------------------------------------------------------------------ 6. GỢI Ý CẢNG CHO TÀU (recommendation)
log("6. Hệ gợi ý cảng cho tàu")
Xc = Xb.tocoo()
df = pd.DataFrame({"v": Xc.row, "p": Xc.col})
test_mask = np.zeros(len(df), bool)
for v, g in df.groupby("v"):
    if len(g) >= 3:
        k = max(1, int(round(0.2 * len(g))))
        test_mask[rng.choice(g.index.values, k, replace=False)] = True
tr, te = df[~test_mask], df[test_mask]
Xtr = sp.csr_matrix((np.ones(len(tr)), (tr.v, tr.p)), shape=(nV, nP))
kp = np.asarray(Xtr.sum(0)).ravel(); kvt = np.asarray(Xtr.sum(1)).ravel()
Dp = sp.diags(1 / np.sqrt(np.maximum(kp, 1))); Dv = sp.diags(1 / np.sqrt(np.maximum(kvt, 1)))
# ItemCF: cosine cảng–cảng
Pn = Xtr @ Dp; Sim = (Pn.T @ Pn).toarray(); np.fill_diagonal(Sim, 0)
users = np.array(sorted(te.v.unique()))
truth = te.groupby("v").p.apply(set).to_dict()
def score(method, U):
    Xu = Xtr[U]
    if method == "Phổ biến (popularity)":
        S = np.tile(kp, (len(U), 1)).astype(float)
    elif method == "ItemCF (cosine)":
        S = (Xu @ Sim)
    elif method == "UserCF (cosine)":
        Vn = Dv @ Xtr; S = ((Vn[U] @ Vn.T) @ Xtr).toarray()
    elif method == "L3 chuẩn hoá":
        S = (Xu @ Dp @ (Xtr.T @ (Dv @ Xtr))).toarray()
    elif method == "L3 + ItemCF (rank-avg)":
        S1 = score("L3 chuẩn hoá", U); S2 = score("ItemCF (cosine)", U)
        S = -(np.argsort(np.argsort(-S1, 1), 1) + np.argsort(np.argsort(-S2, 1), 1)).astype(float)
        return S
    S = np.asarray(S, float)
    return S
def evaluate(method, Kk=(5, 10)):
    res = {f"P@{k}": [] for k in Kk} | {f"R@{k}": [] for k in Kk} | {f"HR@{k}": [] for k in Kk} | {"NDCG@10": []}
    for chunk in np.array_split(users, 12):
        S = score(method, chunk)
        S[Xtr[chunk].nonzero()] = -np.inf
        top = np.argsort(-S, 1)[:, :max(Kk)]
        for row, u in zip(top, chunk):
            t = truth[u]
            for k in Kk:
                h = len(set(row[:k]) & t)
                res[f"P@{k}"].append(h / k); res[f"R@{k}"].append(h / len(t)); res[f"HR@{k}"].append(h > 0)
            dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(row[:10]) if p in t)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(t))))
            res["NDCG@10"].append(dcg / idcg)
    return {k: round(float(np.mean(v)), 4) for k, v in res.items()}
methods = ["Phổ biến (popularity)", "ItemCF (cosine)", "UserCF (cosine)", "L3 chuẩn hoá", "L3 + ItemCF (rank-avg)"]
REC = pd.DataFrame([{"method": m, **evaluate(m)} for m in methods])
REC.to_csv(os.path.join(OUT, "recommend_eval.csv"), index=False, encoding="utf-8-sig")
log("\n" + REC.to_string(index=False))
best = REC.sort_values("NDCG@10", ascending=False).method.iloc[0]
# gợi ý top-10 cho TOÀN BỘ tàu bằng phương pháp tốt nhất (huấn luyện trên toàn bộ dữ liệu)
Xtr_full = Xb.copy()
Xtr, kp_, kvt_ = Xtr_full, np.asarray(Xb.sum(0)).ravel(), np.asarray(Xb.sum(1)).ravel()
kp = kp_; Dp = sp.diags(1 / np.sqrt(np.maximum(kp_, 1))); Dv = sp.diags(1 / np.sqrt(np.maximum(kvt_, 1)))
Pn = Xtr @ Dp; Sim = (Pn.T @ Pn).toarray(); np.fill_diagonal(Sim, 0)
rows = []
for chunk in np.array_split(np.arange(nV), 20):
    S = score(best, chunk); S[Xtr[chunk].nonzero()] = -np.inf
    top = np.argsort(-S, 1)[:, :10]
    for u, row in zip(chunk, top):
        for rnk, p in enumerate(row, 1):
            rows.append({"vessel_id": vessels[u], "vessel": N.loc[vessels[u], "name"], "rank": rnk,
                         "port": ports[p], "port_name": pname[ports[p]], "is_vn": pvn[ports[p]]})
RECO = pd.DataFrame(rows); RECO.to_csv(os.path.join(OUT, "recommend_top10_all_vessels.csv"), index=False, encoding="utf-8-sig")
# cảng tương tự (port-to-port) – top 10 theo cosine
simrows = []
for i in range(nP):
    for j in np.argsort(-Sim[i])[:10]:
        simrows.append({"port": ports[i], "port_name": pname[ports[i]], "similar": ports[j],
                        "similar_name": pname[ports[j]], "cosine": round(float(Sim[i, j]), 4)})
pd.DataFrame(simrows).to_csv(os.path.join(OUT, "similar_ports_top10.csv"), index=False, encoding="utf-8-sig")
summary["recommend"] = {"test_edges": int(test_mask.sum()), "test_vessels": int(len(users)),
                        "eval": REC.to_dict("records"), "best": best}

# ------------------------------------------------------------------ 7. XUẤT GEPHI
log("7. Xuất GEXF cho Gephi")
G = nx.Graph()
for i, row in NB.iterrows():
    attrs = {}
    for k, v in row.items():
        if k == "id":
            continue
        if k in ("name", "kind", "iso3", "is_vn"):
            attrs[k] = "" if pd.isna(v) else str(v)
        elif k in ("degree", "coreness", "community", "leiden"):
            attrs[k] = int(v)
        else:
            attrs[k] = float(v)
    attrs["label"] = attrs["name"] or str(row["id"])
    if row.kind == "port":
        attrs["lat"] = float(N.loc[row.id, "lat"]); attrs["lon"] = float(N.loc[row.id, "lon"])
    else:
        attrs["lat"] = 0.0; attrs["lon"] = 0.0
    G.add_node(row.id, **attrs)
for (a, b), w in zip(gB.get_edgelist(), gB.es["weight"]):
    G.add_edge(names[a], names[b], weight=float(w))
nx.write_gexf(G, os.path.join(OUT, "gephi_bipartite_full.gexf"))
# mạng chiếu cảng–cảng: backbone giữ top-8 cạnh mạnh nhất của mỗi cảng (dễ vẽ trong Gephi)
keep = set()
Ad = A.tocsr()
for i in range(nP):
    a, b = Ad.indptr[i], Ad.indptr[i + 1]
    nb, ww = Ad.indices[a:b], Ad.data[a:b]
    for j in nb[np.argsort(-ww)[:8]]:
        keep.add((min(i, j), max(i, j)))
H = nx.Graph()
leiden_port = dict(zip(ports, ref[nV:]))
for i, row in NP_.iterrows():
    H.add_node(row.id, label=str(row["name"]), iso3=str(row.iso3), is_vn=str(row.is_vn), lat=float(row.lat), lon=float(row.lon),
               degree=int(row.degree), pagerank=float(row.pagerank), betweenness=float(row.betweenness),
               coreness=int(row.coreness), community=int(leiden_port[row.id]))
for i, j in keep:
    H.add_edge(ports[i], ports[j], weight=float(Ad[i, j]))
nx.write_gexf(H, os.path.join(OUT, "gephi_port_projection_backbone.gexf"))
NP_["community"] = [int(leiden_port[p]) for p in ports]
NP_.to_csv(os.path.join(OUT, "metrics_port_projection.csv"), index=False, encoding="utf-8-sig")
summary["gephi"] = {"bipartite_nodes": G.number_of_nodes(), "bipartite_edges": G.number_of_edges(),
                    "backbone_nodes": H.number_of_nodes(), "backbone_edges": H.number_of_edges()}

# ------------------------------------------------------------------ 8. HÌNH
log("8. Vẽ hình")
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(list(hist_B.keys()), list(hist_B.values()), color="#2072B7"); ax[0].set_title("Độ dài đường đi ngắn nhất – mạng hai phía")
ax[1].bar(list(hist_P.keys()), list(hist_P.values()), color="#E81F26"); ax[1].set_title("Độ dài đường đi ngắn nhất – mạng cảng–cảng")
for a in ax: a.set_xlabel("Số bước"); a.set_ylabel("Số cặp node")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "03_path_length.png")); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, (x, y) in rob.items():
    ax[0].plot(np.array(x) * 100, y, marker="o", ms=3, label=k)
ax[0].set_xlabel("% cảng bị gỡ"); ax[0].set_ylabel("Tỷ lệ node trong LCC"); ax[0].legend(); ax[0].set_title("Độ bền khi gỡ cảng")
ax[1].bar(kcore_dist.index, kcore_dist.values, color="#044F9E"); ax[1].set_yscale("log")
ax[1].set_xlabel("k-core (coreness)"); ax[1].set_ylabel("Số node"); ax[1].set_title("Phân rã k-core mạng hai phía")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "04_robustness_kcore.png")); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
for i, model in enumerate(["IC", "LT"]):
    d = INF[INF.model == model]
    for s, g in d.groupby("strategy"):
        ax[i].plot(g.k, g.spread_pct, marker="o", label=s)
    ax[i].set_title(f"Mô hình {model}: độ lan truyền theo số seed"); ax[i].set_xlabel("Số cảng seed k"); ax[i].set_ylabel("% cảng bị ảnh hưởng")
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "05_influence_ic_lt.png")); plt.close()

fig, ax = plt.subplots(figsize=(8, 3.6))
mets = ["P@5", "R@10", "HR@10", "NDCG@10"]; w = 0.16
for i, (_, r_) in enumerate(REC.iterrows()):
    ax.bar(np.arange(len(mets)) + i * w, [r_[m] for m in mets], w, label=r_.method)
ax.set_xticks(np.arange(len(mets)) + 2 * w); ax.set_xticklabels(mets); ax.legend(fontsize=8); ax.set_title("Đánh giá hệ gợi ý cảng (che 20% cảng của mỗi tàu)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "06_recommend_eval.png")); plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
topc = prof.head(8).community.tolist(); cmap = plt.get_cmap("tab10")
for i, c in enumerate(topc):
    sub = NP_[NP_.community == c]
    ax.scatter(sub.lon, sub.lat, s=6 + 60 * sub.pagerank / NP_.pagerank.max(), color=cmap(i), alpha=.7, label=f"Cụm {c}")
rest = NP_[~NP_.community.isin(topc)]
ax.scatter(rest.lon, rest.lat, s=4, color="#bbbbbb", alpha=.5, label="Khác")
ax.set_xlim(-180, 180); ax.set_ylim(-60, 75); ax.set_xlabel("Kinh độ"); ax.set_ylabel("Vĩ độ")
ax.set_title("Cộng đồng Leiden của cảng (kích thước ~ PageRank)"); ax.legend(fontsize=7, ncol=3, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "07_community_map.png")); plt.close()

fig, ax = plt.subplots(figsize=(6, 4.5))
im = ax.imshow(corr.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right"); ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Tương quan Spearman giữa các độ đo (cảng)"); plt.colorbar(im)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "08_metric_corr.png")); plt.close()

# ------------------------------------------------------------------ 9. TÓM TẮT
topP = NB[NB.kind == "port"].sort_values("pagerank", ascending=False).head(10)
summary["top_ports"] = {m: NB[NB.kind == "port"].sort_values(m, ascending=False).head(10).name.tolist()
                        for m in ["degree", "pagerank", "betweenness", "closeness", "eigenvector"]}
summary["top_ports_proj"] = {m: NP_.sort_values(m, ascending=False).head(10).name.tolist()
                             for m in ["strength", "pagerank", "betweenness", "closeness"]}
summary["top_ports_table"] = topP[["name", "degree", "pagerank", "betweenness", "closeness", "eigenvector", "coreness"]].round(5).to_dict("records")
summary["port_proj_stats"] = {"nodes": gP.vcount(), "edges": gP.ecount(), "density": round(gP.density(), 4),
                              "assortativity": round(gP.assortativity_degree(directed=False), 4),
                              "bip_assortativity": round(gB.assortativity_degree(directed=False), 4)}
summary["spearman_ports"] = corr.to_dict()
summary["runtime_s"] = round(time.time() - T0, 1)
with open(os.path.join(OUT, "summary_full.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
shutil.make_archive(OUT.rstrip("/") .replace("sna_out", "sna_full_output"), "zip", os.path.dirname(OUT) or ".", os.path.basename(OUT))
log("XONG – xem", OUT)
