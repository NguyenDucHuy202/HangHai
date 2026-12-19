"""10. Mạng hai phía tàu – cảng (8.186 node): độ đo, đường đi, thành phần liên thông, cộng đồng, ego-network."""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.theme import apply_theme, COLOR_PRIMARY_BLUE, COLOR_VN_RED, COMMUNITY_PALETTE_20
from core.bip_data import bip_available, load_bip, load_bip_summary, bfs_path, ego, bip_adjacency
from components.hud import render_hud
from components.bip_map import port_map, VIEW_WORLD, VIEW_ASIA

apply_theme()
st.title("Mạng hai phía Tàu – Cảng")
st.caption("Two-mode network từ 138.340 lượt ghé cảng (Global Fishing Watch, 19/05–15/11/2026): "
           "tàu ↔ cảng, trọng số = số lượt ghé. Quy mô 5.000–10.000 node theo yêu cầu đề tài.")

if not bip_available():
    st.error("Chưa có artifacts/bip/. Chạy `python tools/build_bip_artifacts.py <bip_out> <sna_out>` trước.")
    st.stop()

S = load_bip_summary()
nodes = load_bip("nodes")
ports = load_bip("ports")
inp, pth, cmp_ = S["input"], S["paths"], S["components"]

render_hud([
    {"title": "TỔNG SỐ NODE", "value": f"{inp['nodes']:,}", "delta": "5K–10K ✓", "icon": "network"},
    {"title": "TÀU", "value": f"{inp['vessels']:,}", "icon": "ship"},
    {"title": "CẢNG", "value": f"{inp['ports']:,}", "delta": f"{inp['vn_ports']} cảng VN", "icon": "port"},
    {"title": "CẠNH TÀU→CẢNG", "value": f"{inp['edges']:,}", "icon": "route"},
    {"title": "THÀNH PHẦN LỚN NHẤT", "value": f"{cmp_['lcc_frac']*100:.1f}%", "delta": f"{cmp_['n_components']} thành phần", "icon": "layers"},
    {"title": "ĐƯỜNG KÍNH · APL", "value": f"{pth['bip_diameter']} · {pth['bip_apl']}", "icon": "compass"},
])

t1, t2, t3, t4, t5 = st.tabs(["Độ đo trung tâm", "Phân tích đường đi", "Thành phần liên thông & độ bền",
                              "Cộng đồng", "Ego-network"])

METRICS = {"degree": "Bậc (số đối tác khác nhau)", "strength": "Cường độ (tổng lượt ghé)", "pagerank": "PageRank",
           "eigenvector": "Eigenvector", "closeness": "Closeness (trong LCC)", "harmonic": "Harmonic",
           "betweenness": "Betweenness", "coreness": "k-core", "hits": "HITS", "bip_clustering": "Clustering hai phía"}

# ------------------------------------------------------------------ 1. độ đo
with t1:
    c1, c2, c3 = st.columns([1, 1, 1])
    kind = c1.radio("Loại node", ["port", "vessel"], format_func=lambda x: "Cảng" if x == "port" else "Tàu", horizontal=True)
    metric = c2.selectbox("Độ đo", list(METRICS), format_func=METRICS.get, index=2)
    only_vn = c3.checkbox("Chỉ cảng Việt Nam", value=False, disabled=(kind == "vessel"))
    d = nodes[nodes.kind == kind]
    if only_vn and kind == "port":
        d = d[d.is_vn]
    top = d.sort_values(metric, ascending=False).head(20)
    colA, colB = st.columns([1.1, 1])
    with colA:
        fig = px.bar(top[::-1], x=metric, y="name", orientation="h", height=560,
                     color=top[::-1]["is_vn"].map({True: "Việt Nam", False: "Khác"}) if kind == "port" else None,
                     color_discrete_map={"Việt Nam": COLOR_VN_RED, "Khác": COLOR_PRIMARY_BLUE},
                     labels={metric: METRICS[metric], "name": "", "color": ""})
        fig.update_layout(margin=dict(l=0, r=10, t=30, b=0), title=f"Top 20 {'cảng' if kind == 'port' else 'tàu'} theo {METRICS[metric]}")
        st.plotly_chart(fig, width="stretch")
    with colB:
        if kind == "port":
            st.pydeck_chart(port_map(d, metric, view=VIEW_WORLD, height=560, label=METRICS[metric]))
        else:
            st.dataframe(top[["name", "vtype", "flag", "degree", "strength", "pagerank", "betweenness"]],
                         hide_index=True, width="stretch", height=560)
    st.markdown("##### Tương quan Spearman giữa các độ đo (cảng)")
    _c = load_bip("metrics_port_spearman")
    corr = _c.set_index(_c.columns[0])
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1, height=420),
                    width="stretch")
    with st.expander("Bảng đầy đủ độ đo (tải CSV)"):
        st.dataframe(d.drop(columns=["lat", "lon"], errors="ignore"), hide_index=True, width="stretch")
        st.download_button("Tải CSV", d.to_csv(index=False).encode("utf-8-sig"), file_name=f"metrics_{kind}.csv")

# ------------------------------------------------------------------ 2. đường đi
with t2:
    adj, nm = bip_adjacency()
    opts = nodes.sort_values("degree", ascending=False)
    label = {r.id: f"{'⚓' if r.kind == 'port' else '🚢'} {r.name}" for r in opts.itertuples()}
    ids = opts.id.tolist()
    c1, c2 = st.columns(2)
    a = c1.selectbox("Điểm đầu", ids, index=ids.index("P:VNM:PHU MY") if "P:VNM:PHU MY" in ids else 0, format_func=label.get)
    b = c2.selectbox("Điểm cuối", ids, index=ids.index("P:USA:LOS ANGELES") if "P:USA:LOS ANGELES" in ids else 1, format_func=label.get)
    p = bfs_path(a, b)
    if p:
        st.success(f"Đường đi ngắn nhất: **{len(p) - 1} bước**")
        st.markdown(" → ".join(f"**{nm.get(x, x)}**" if x.startswith("P:") else f"_{nm.get(x, x)}_" for x in p))
        pp = nodes.set_index("id").loc[[x for x in p if x.startswith("P:")]].dropna(subset=["lat"])
        if len(pp) > 1:
            from components.bip_map import route_layer
            from components.deck_map import render_deck
            import pydeck as pdk
            lay = pdk.Layer("ScatterplotLayer", data=pp.reset_index()[["lon", "lat", "name"]], get_position=["lon", "lat"],
                            get_radius=60000, get_fill_color=[218, 37, 29, 230], pickable=True)
            st.pydeck_chart(render_deck([route_layer(pp[["lon", "lat"]].values.tolist()), lay], view_state=VIEW_WORLD,
                                        tooltip={"text": "{name}"}, map_style="satellite", height=420))
        st.caption("Trên mạng hai phía, đường đi luôn xen kẽ cảng – tàu – cảng; 2 bước giữa hai cảng nghĩa là có ít nhất một tàu ghé cả hai.")
    else:
        st.warning("Hai node không cùng thành phần liên thông.")
    c1, c2 = st.columns(2)
    hb = pd.Series(pth["bip_hist"]).rename(index=int).sort_index()
    hp = pd.Series(pth["port_hist"]).rename(index=int).sort_index()
    c1.plotly_chart(px.bar(x=hb.index, y=hb.values, labels={"x": "Số bước", "y": "Số cặp node"},
                           title=f"Mạng hai phía · đường kính {pth['bip_diameter']} · APL {pth['bip_apl']}"), width="stretch")
    c2.plotly_chart(px.bar(x=hp.index, y=hp.values, labels={"x": "Số bước", "y": "Số cặp cảng"},
                           title=f"Mạng chiếu cảng–cảng · đường kính {pth['port_diameter']} · APL {pth['port_apl']}",
                           color_discrete_sequence=[COLOR_VN_RED]), width="stretch")
    st.info(f"**Small-world (mạng cảng–cảng):** clustering {pth['port_avg_clustering']} so với {pth['rand_clustering']} của đồ thị ngẫu nhiên "
            f"cùng kích thước; APL {pth['port_apl']} so với {pth['rand_apl']} → σ = {pth['small_world_sigma']}. "
            "Lưu ý: phép chiếu từ mạng hai phía tự tạo nhiều tam giác nên σ cao hơn mạng gốc.")

# ------------------------------------------------------------------ 3. thành phần liên thông
with t3:
    comp = load_bip("components")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown("##### Các thành phần liên thông")
        st.dataframe(comp[["component", "size", "vessels", "ports", "ports_list"]], hide_index=True, width="stretch")
        st.markdown(f"- **Điểm khớp (articulation points):** {cmp_['articulation_points']} node, trong đó {cmp_['articulation_ports']} cảng\n"
                    f"- **Cầu (bridges):** {cmp_['bridges']} cạnh\n"
                    f"- **k-core lớn nhất:** {cmp_['max_coreness_bip']} (mạng hai phía) · {cmp_['port_proj_max_coreness']} (mạng chiếu, {cmp_['port_proj_inner_core_size']} cảng lõi)")
        st.markdown("**Cảng điểm khớp quan trọng nhất:** " + ", ".join(cmp_["top_articulation_ports"]))
    with c2:
        rob = load_bip("robustness")
        fig = go.Figure()
        for col in rob.columns[1:]:
            fig.add_trace(go.Scatter(x=rob.frac_ports_removed * 100, y=rob[col], mode="lines+markers", name=col))
        fig.update_layout(title="Độ bền: tỷ lệ node còn trong thành phần lớn nhất khi gỡ cảng",
                          xaxis_title="% cảng bị gỡ", yaxis_title="Tỷ lệ LCC", height=420)
        st.plotly_chart(fig, width="stretch")
        kc = nodes.coreness.value_counts().sort_index()
        st.plotly_chart(px.bar(x=kc.index, y=kc.values, log_y=True, labels={"x": "coreness", "y": "Số node"},
                               title="Phân rã k-core mạng hai phía", height=300), width="stretch")

# ------------------------------------------------------------------ 4. cộng đồng
with t4:
    cc = load_bip("community_compare")
    st.markdown("##### So sánh 4 thuật toán phát hiện cộng đồng trên mạng hai phía")
    st.dataframe(cc, hide_index=True, width="stretch")
    st.caption("modularity: Newman trên đồ thị hai phía như đồ thị thường · barber_Q: modularity Barber dành riêng cho mạng hai phía · NMI so với Leiden.")
    prof = load_bip("community_profile_leiden")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("##### Hồ sơ cộng đồng Leiden")
        st.dataframe(prof, hide_index=True, width="stretch", height=470)
    with c2:
        pmap = ports.copy()
        st.pydeck_chart(port_map(pmap, "community", color="community", view=VIEW_WORLD, height=470, label="Cộng đồng"))

# ------------------------------------------------------------------ 5. ego network
with t5:
    pl = ports.sort_values("strength", ascending=False)
    pick = st.selectbox("Chọn cảng", pl.id.tolist(), format_func=lambda x: pl.set_index("id").name.get(x, x))
    lim = st.slider("Số tàu hiển thị tối đa", 10, 80, 30)
    vs, es = ego(pick, radius=1, limit=lim)
    G = nx.Graph()
    G.add_nodes_from(vs)
    G.add_edges_from(es)
    # thêm cảng lân cận bậc 2 (qua các tàu đã chọn), giới hạn 40 cảng phổ biến nhất
    adj, nm = bip_adjacency()
    cnt = {}
    for v in vs:
        if v.startswith("V:"):
            for p2 in adj[v]:
                if p2 != pick:
                    cnt[p2] = cnt.get(p2, 0) + 1
    for p2, _ in sorted(cnt.items(), key=lambda x: -x[1])[:40]:
        for v in vs:
            if v.startswith("V:") and p2 in adj[v]:
                G.add_edge(v, p2)
    pos = nx.spring_layout(G, seed=1, k=0.6)
    ex, ey = [], []
    for u, w in G.edges():
        ex += [pos[u][0], pos[w][0], None]
        ey += [pos[u][1], pos[w][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#CBD5E1", width=0.6), hoverinfo="none"))
    for kind_, col, sym in [("V:", "#0077B6", "circle"), ("P:", COLOR_VN_RED, "square")]:
        ns = [n for n in G.nodes if n.startswith(kind_)]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers",
                                 marker=dict(size=[22 if n == pick else (11 if kind_ == "P:" else 7) for n in ns], color=col, symbol=sym),
                                 text=[nm.get(n, n) for n in ns], hoverinfo="text", name="Tàu" if kind_ == "V:" else "Cảng"))
    fig.update_layout(height=620, xaxis=dict(visible=False), yaxis=dict(visible=False), title=f"Ego-network hai phía của {nm.get(pick, pick)}")
    st.plotly_chart(fig, width="stretch")
