"""12. Hệ gợi ý cảng cho tàu (Recommendation) + đánh giá + dự đoán liên kết tàu→cảng."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

from core.theme import apply_theme, COLOR_VN_RED, COLOR_PRIMARY_BLUE
from core.bip_data import bip_available, load_bip, bip_adjacency, recommend_for_ports
from components.hud import render_hud
from components.bip_map import VIEW_WORLD
from components.deck_map import render_deck

apply_theme()
st.title("Gợi ý cảng cho tàu")
st.caption("Bài toán gợi ý trên mạng hai phía: với mỗi tàu, đề xuất các cảng tàu chưa ghé nhưng nhiều khả năng sẽ ghé, "
           "dựa trên hành vi của các tàu có lịch trình tương tự (lọc cộng tác) và cấu trúc đường đi độ dài 3.")

if not bip_available():
    st.error("Chưa có artifacts/bip/.")
    st.stop()

nodes = load_bip("nodes")
ports = load_bip("ports")
ev = load_bip("recommend_eval")
best = ev.sort_values("NDCG@10", ascending=False).iloc[0]
pop = ev[ev.method.str.startswith("Phổ biến")].iloc[0]
render_hud([
    {"title": "PHƯƠNG PHÁP TỐT NHẤT", "value": best.method.split(" (")[0], "icon": "ai"},
    {"title": "HIT RATE@10", "value": f"{best['HR@10']*100:.1f}%", "delta": f"phổ biến: {pop['HR@10']*100:.1f}%", "icon": "target"},
    {"title": "RECALL@10", "value": f"{best['R@10']:.3f}", "icon": "check"},
    {"title": "NDCG@10", "value": f"{best['NDCG@10']:.3f}", "delta": f"×{best['NDCG@10']/pop['NDCG@10']:.1f} so với phổ biến", "icon": "star"},
])

adj, nm = bip_adjacency()
pinfo = ports.set_index("id")


def mini_map(visited, recs):
    a = pinfo.loc[[p for p in visited if p in pinfo.index]].dropna(subset=["lat"]).reset_index()
    b = pinfo.loc[[p for p in recs if p in pinfo.index]].dropna(subset=["lat"]).reset_index()
    a["kind"], b["kind"] = "Đã ghé", "Gợi ý"
    l1 = pdk.Layer("ScatterplotLayer", data=a[["lon", "lat", "name", "kind"]], get_position=["lon", "lat"], get_radius=32000,
                   get_fill_color=[0, 119, 182, 165], radius_min_pixels=2, radius_max_pixels=8, pickable=True)
    l2 = pdk.Layer("ScatterplotLayer", data=b[["lon", "lat", "name", "kind"]], get_position=["lon", "lat"], get_radius=45000,
                   get_fill_color=[245, 158, 11, 175], radius_min_pixels=3, radius_max_pixels=10, pickable=True,
                   stroked=True, get_line_color=[120, 53, 15, 180], line_width_min_pixels=1)
    return render_deck([l1, l2], view_state=VIEW_WORLD, tooltip={"text": "{kind}: {name}"}, map_style="satellite", height=430)


t1, t2, t3, t4 = st.tabs(["Gợi ý cho một tàu", "Tàu giả định", "Cảng tương tự", "Đánh giá mô hình"])

with t1:
    rec = load_bip("recommend_top10_all_vessels")
    vs = nodes[nodes.kind == "vessel"].sort_values("degree", ascending=False)
    lab = {r.id: f"{r.name} · {r.vtype} · cờ {r.flag} · {int(r.degree)} cảng" for r in vs.itertuples()}
    v = st.selectbox("Chọn tàu (sắp theo số cảng đã ghé)", vs.id.tolist(), format_func=lab.get)
    visited = adj.get(v, [])
    r = rec[rec.vessel_id == v].sort_values("rank")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.markdown(f"**Đã ghé {len(visited)} cảng:** " + ", ".join(nm.get(p, p) for p in visited[:25]) + ("…" if len(visited) > 25 else ""))
        st.markdown("**Top 10 cảng gợi ý**")
        st.dataframe(r[["rank", "port_name", "is_vn"]].rename(columns={"rank": "#", "port_name": "Cảng", "is_vn": "VN"}),
                     hide_index=True, width="stretch")
    with c2:
        st.pydeck_chart(mini_map(visited, r.port.tolist()))

with t2:
    pl = ports.sort_values("strength", ascending=False)
    pick = st.multiselect("Chọn các cảng tàu đã ghé", pl.id.tolist(), default=pl[pl.is_vn].id.head(2).tolist(),
                          format_func=lambda x: pinfo.name.get(x, x))
    k = st.slider("Số gợi ý", 5, 30, 10)
    if pick:
        out = recommend_for_ports(pick, k)
        out["Cảng"] = out.port.map(pinfo.name)
        out["Quốc gia"] = out.port.map(pinfo.iso3)
        c1, c2 = st.columns([1, 1.3])
        c1.dataframe(out[["Cảng", "Quốc gia", "score"]].rename(columns={"score": "Điểm ItemCF"}), hide_index=True, width="stretch")
        with c2:
            st.pydeck_chart(mini_map(pick, out.port.tolist()))

with t3:
    sim = load_bip("similar_ports_top10")
    pl = ports.sort_values("strength", ascending=False)
    p = st.selectbox("Cảng", pl.id.tolist(), format_func=lambda x: pinfo.name.get(x, x), key="simp")
    s = sim[sim.port == p]
    st.plotly_chart(px.bar(s[::-1], x="cosine", y="similar_name", orientation="h", height=420,
                           labels={"cosine": "Độ tương tự cosine (tập tàu chung)", "similar_name": ""},
                           title=f"10 cảng có tập tàu giống {pinfo.name.get(p, p)} nhất"), width="stretch")

with t4:
    st.markdown("##### Hệ gợi ý — che ngẫu nhiên 20% cảng của mỗi tàu (tàu có ≥ 3 cảng), xếp hạng toàn bộ cảng chưa ghé")
    st.dataframe(ev, hide_index=True, width="stretch")
    m = ev.melt(id_vars="method", value_vars=["P@5", "R@10", "HR@10", "NDCG@10"])
    st.plotly_chart(px.bar(m, x="variable", y="value", color="method", barmode="group", height=380,
                           labels={"variable": "", "value": "", "method": "Phương pháp"}), width="stretch")
    try:
        lp = load_bip("linkpred_eval")
        st.markdown("##### Dự đoán liên kết tàu→cảng (che 10% cạnh, AUC/AP)")
        st.dataframe(lp, hide_index=True, width="stretch")
    except Exception:
        pass
    st.info("**Diễn giải:** ItemCF (cosine giữa các cảng theo tập tàu chung) cho kết quả tốt nhất: với 10 gợi ý, gần 70% tàu có ít nhất "
            "một cảng thật sự đã ghé (bị che) nằm trong danh sách, gấp khoảng 1,6 lần gợi ý theo độ phổ biến. "
            "L3 chuẩn hoá mạnh ở bài toán phân loại cạnh (AUC 0,953) nhưng xếp hạng top-k kém hơn ItemCF.")
