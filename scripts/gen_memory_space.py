# -*- coding: utf-8 -*-
"""生成 知微记忆空间可视化 静态页 (memory_space.html)

画布:
  1. 双曲圆盘(Poincare disk):概念节点按抽象度分布(抽象靠球心,具体靠球面)
  2. 记忆点:属于概念的记忆,标在概念附近
  3. 矛盾环:跨越概念的矛盾记忆用红色弧线连成环,环心跳动动画

数据来源:
  - local-kb/data/clusters/concept_labels.json  (概念+terms)
  - local-kb/data/clusters/cycles_report.json   (矛盾环)
纯前端 Canvas 绘制,无依赖,浏览器直接打开 / 录屏。
"""
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent  # .../local-kb
CLUSTER = ROOT / "data" / "clusters"

# ── 读数据 ──
labels = json.load(open(CLUSTER / "concept_labels.json", encoding="utf-8"))
cycles = json.load(open(CLUSTER / "cycles_report.json", encoding="utf-8"))["cycles"]

# 每个 cluster 的抽象度: label 层级越深越抽象(靠球心)
def abstractness(name):
    depth = name.count("/") + 1
    return max(0.15, min(0.85, 0.2 + depth * 0.22))

# 概念: 每个 cluster 一个节点(避免共享 label 被合并), 短名 + 完整层级名
concepts = []
for cid in sorted(labels["labels"], key=int):
    full = labels["labels"][cid]
    parts = full.split("/")
    name = parts[-1] if len(parts) > 1 else parts[0]
    concepts.append({
        "name": name,
        "full": full,
        "r": abstractness(full),   # 0=球心抽象 1=球面具体
        "terms": labels["terms"].get(cid, [])[:4],
    })
# 短名重复时用完整层级名区分(如 "健康状态/运动计划" 与 "健康隐瞒")
seen = {}
for c in concepts:
    if c["name"] in seen:
        c["name"] = c["full"]
    else:
        seen[c["name"]] = True

# 环数据(选 cross_level 或高置信的展示, 前 6 个)
rings = [c for c in cycles if c.get("cross_level") or c.get("confidence", 0) >= 0.8][:6]
if len(rings) < 3:
    rings = sorted(cycles, key=lambda c: -c.get("confidence", 0))[:6]

# ── 生成 HTML ──
W, H = 900, 900
CX, CY = W // 2, H // 2
RADIUS = 360

def concept_pos(idx, n, r):
    # 球内随机但分层: 同一层绕圈
    ang = (2 * math.pi * idx / max(n, 1)) - math.pi / 2
    return CX + r * RADIUS * 0.82 * math.cos(ang), CY + r * RADIUS * 0.82 * math.sin(ang)

def ring_angle(i, n):
    return (2 * math.pi * i / max(n, 1)) - math.pi / 2

# JS 数据
concepts_js = []
for i, c in enumerate(concepts):
    x, y = concept_pos(i, len(concepts), c["r"])
    concepts_js.append({"name": c["name"], "x": round(x), "y": round(y),
                        "r": c["r"], "terms": c["terms"]})

rings_js = []
for c in rings:
    mems = [m for m in c.get("memories", []) if m]
    pts = []
    for j, m in enumerate(mems[:8]):
        a = ring_angle(j, max(len(mems[:8]), 1))
        pts.append({"x": round(CX + RADIUS * 0.68 * math.cos(a)),
                    "y": round(CY + RADIUS * 0.68 * math.sin(a)),
                    "label": m.replace(".md", "").replace("_", " ")})
    rings_js.append({
        "id": c["cycle_id"],
        "type": c["cycle_type"],
        "conf": round(c.get("confidence", 0), 2),
        "desc": (c.get("description") or "")[:80].replace("描述：", ""),
        "pts": pts,
        "color": "#E64A19" if c["cycle_type"] == "contradiction" else "#4A90D9",
    })

html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>知微 · 记忆空间可视化</title>
<style>
  body {{ margin:0; background:#0d1117; color:#e6edf3; font-family:'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif; }}
  .wrap {{ display:flex; height:100vh; }}
  .canvas-wrap {{ flex:1; display:flex; align-items:center; justify-content:center; position:relative; }}
  #cv {{ background:radial-gradient(circle at 50% 40%, #16202e 0%, #0d1117 70%); }}
  .side {{ width:340px; padding:24px; overflow-y:auto; border-left:1px solid #21262d; }}
  h1 {{ font-size:20px; margin:0 0 6px; }}
  .sub {{ font-size:13px; color:#8b949e; margin-bottom:20px; line-height:1.6; }}
  .legend {{ font-size:12px; color:#8b949e; margin-bottom:14px; }}
  .ring-card {{ background:#161b22; border:1px solid #21262d; border-radius:10px; padding:12px; margin-bottom:10px; cursor:pointer; transition:border .2s; }}
  .ring-card:hover, .ring-card.active {{ border-color:{'{color}' if False else '#E64A19'}; }}
  .ring-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .ring-id {{ font-weight:600; font-size:14px; }}
  .ring-conf {{ font-size:12px; color:#E64A19; }}
  .ring-desc {{ font-size:12px; color:#8b949e; margin-top:6px; line-height:1.5; }}
  .legend-dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; vertical-align:-1px; }}
  .tip {{ position:absolute; bottom:18px; left:50%; transform:translateX(-50%); font-size:12px; color:#484f58; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="canvas-wrap">
    <canvas id="cv" width="{W}" height="{H}"></canvas>
    <div class="tip">双曲圆盘 · 越靠球心越抽象，越靠球面越具体 · 红弧 = 矛盾环</div>
  </div>
  <div class="side">
    <h1>知微 · 记忆空间</h1>
    <div class="sub">记忆不是一堆聊天记录，是带几何结构的空间。<br>概念按抽象度落在双曲圆盘里，矛盾环把「说没事」和「记录里的疼」连成闭合回路。</div>
    <div class="legend"><span class="legend-dot" style="background:#4A90D9"></span>概念节点
      <span class="legend-dot" style="background:#E64A19;margin-left:10px"></span>矛盾环</div>
    <div id="ringList"></div>
  </div>
</div>
<script>
const CONCEPTS = {json.dumps(concepts_js, ensure_ascii=False)};
const RINGS = {json.dumps(rings_js, ensure_ascii=False)};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const CX = {CX}, CY = {CY}, RADIUS = {RADIUS};
let activeRing = -1;
let t = 0;

// 环列表
const list = document.getElementById('ringList');
RINGS.forEach((r, i) => {{
  const d = document.createElement('div');
  d.className = 'ring-card';
  d.innerHTML = `<div class="ring-head"><span class="ring-id">${{r.id}} · ${{r.type === 'contradiction' ? '矛盾环' : '持续性问题'}}</span>
    <span class="ring-conf">${{Math.round(r.conf * 100)}}% 置信</span></div>
    <div class="ring-desc">${{r.desc}}</div>`;
  d.onclick = () => {{ activeRing = activeRing === i ? -1 : i; render(); }};
  list.appendChild(d);
}});

function render() {{
  ctx.clearRect(0, 0, {W}, {H});
  t += 0.016;

  // 外圆(双曲边界)
  ctx.beginPath(); ctx.arc(CX, CY, RADIUS, 0, Math.PI * 2);
  ctx.strokeStyle = '#30363d'; ctx.lineWidth = 2; ctx.stroke();
  // 辅助环(抽象度刻度)
  for (const rr of [0.33, 0.66]) {{
    ctx.beginPath(); ctx.arc(CX, CY, RADIUS * rr, 0, Math.PI * 2);
    ctx.strokeStyle = '#1c2128'; ctx.lineWidth = 1; ctx.stroke();
  }}
  ctx.font = '12px sans-serif'; ctx.fillStyle = '#484f58';
  ctx.fillText('抽象', CX - RADIUS * 0.9, CY - 6);
  ctx.fillText('具体', CX + RADIUS * 0.78, CY - 6);

  // 概念连线(树状: 抽象概念在球心连向具体)
  ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
  for (const c of CONCEPTS) {{
    ctx.beginPath(); ctx.moveTo(CX, CY); ctx.lineTo(c.x, c.y); ctx.stroke();
  }}

  // 概念节点
  for (const c of CONCEPTS) {{
    const pulse = 1 + 0.04 * Math.sin(t * 2 + c.x);
    ctx.beginPath(); ctx.arc(c.x, c.y, 16 * pulse, 0, Math.PI * 2);
    ctx.fillStyle = '#4A90D9'; ctx.fill();
    ctx.strokeStyle = '#79b8ff'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.font = 'bold 14px sans-serif'; ctx.fillStyle = '#e6edf3';
    ctx.textAlign = 'center';
    ctx.fillText(c.name, c.x, c.y + 32);
    ctx.font = '11px sans-serif'; ctx.fillStyle = '#8b949e';
    if (c.terms && c.terms.length) ctx.fillText(c.terms.slice(0, 3).join(' · '), c.x, c.y + 48);
  }}

  // 矛盾环
  RINGS.forEach((r, i) => {{
    const on = activeRing === i;
    const pulse = on ? 1.6 + 0.15 * Math.sin(t * 3) : 1;
    // 记忆点 + 连线成环
    ctx.strokeStyle = on ? r.color : 'rgba(230,74,25,0.35)';
    ctx.lineWidth = on ? 2.5 : 1.2;
    ctx.beginPath();
    r.pts.forEach((p, j) => {{
      if (j === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
    }});
    ctx.closePath(); ctx.stroke();
    // 节点
    r.pts.forEach((p, j) => {{
      ctx.beginPath(); ctx.arc(p.x, p.y, (on ? 6 : 4) * pulse, 0, Math.PI * 2);
      ctx.fillStyle = on ? r.color : '#8b949e'; ctx.fill();
      if (on) {{
        ctx.font = '10px sans-serif'; ctx.fillStyle = '#c9d1d9'; ctx.textAlign = 'center';
        ctx.fillText(p.label, p.x, p.y - 10);
      }}
    }});
    // 环心 label
    if (on) {{
      ctx.font = 'bold 13px sans-serif'; ctx.fillStyle = r.color; ctx.textAlign = 'center';
      ctx.fillText(r.id, CX, CY + RADIUS * 0.68 + 26);
    }}
  }});

  requestAnimationFrame(render);
}}
render();
</script>
</body>
</html>"""

out = ROOT / "docs" / "memory_space.html"
out.write_text(html, encoding="utf-8")
print(f"已生成: {out}")
print(f"概念节点: {len(concepts_js)}, 矛盾环: {len(rings_js)}")
for c in concepts_js:
    print(f"  - {c['name']} (r={c['r']}) terms={c['terms']}")
