"""
Pêndulo Simples — Experimento 8
Dashboard interativo com Plotly · versão refatorada
"""
import numpy as np
import plotly.graph_objects as go

# ── Paleta & tipografia ───────────────────────────────────────────────────────
C = dict(
    primary = "#1E6A9B",   # azul científico
    coral   = "#E8603C",   # pontos experimentais
    ref     = "#64748B",   # linha de referência
    grid    = "#E2E8F0",
    text    = "#1E293B",
    navy    = "#0D1B2A",
)
MONO  = "IBM Plex Mono, Consolas, monospace"
SANS  = "Inter, Segoe UI, Arial, sans-serif"

G_REF  = 9.780   # São Paulo
L_ANG  = 0.70    # comprimento fixo para experimento de ângulo

# ── Dados brutos ──────────────────────────────────────────────────────────────
L = np.array([0.29, 0.40, 0.49, 0.59, 0.70])
T = np.array([1.080, 1.264, 1.406, 1.546, 1.685])   # valores pré-calculados

raw10T_L = [
    [10.85, 10.70, 10.87],
    [12.72, 12.69, 12.65],
    [14.12, 14.10, 13.93],
    [15.40, 15.46, 15.52],
    [17.01, 16.48, 16.52],
]

ANG = np.array([20, 30, 40, 50, 90])
raw10T_ang = [
    [17.01, 16.98, 16.52],
    [17.25, 17.20, 17.16],
    [17.39, 17.35, 17.29],
    [17.47, 17.60, 17.37],
    [19.03, 18.82, 18.84],
]

# ── Funções utilitárias ───────────────────────────────────────────────────────
def period_stats(raw10T):
    """De medições 10T → média, desvio-padrão e string de exibição."""
    arr = [[v / 10 for v in r] for r in raw10T]
    T_m = np.array([np.mean(r) for r in arr])
    T_s = np.array([np.std(r)  for r in arr])
    T_str = [f"{r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}" for r in arr]
    return T_m, T_s, T_str


def calc_g(T_arr, L_arr):
    """g = (2π/T)² · L"""
    return (2 * np.pi / T_arr) ** 2 * L_arr


def g_err(T_arr, T_std, L_arr):
    """Propagação de incerteza de T → g."""
    return 2 * calc_g(T_arr, L_arr) * T_std / T_arr


def pct_dev(arr, ref=G_REF):
    return np.abs(arr - ref) / ref * 100


def base_layout(**kw):
    """Layout base do Plotly — evita repetição.

    Legenda DENTRO da área do plot (x=0.01, y=0.99) com background semi-opaco.
    Por estar no sistema de coordenadas do plot (y < 1.0), o Plotly não aloca
    espaço externo para ela — a área de dados dos 3 charts fica pixel-idêntica
    independente do número de itens na legenda.
    """
    d = dict(
        template      = "plotly_white",
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        font          = dict(family=MONO, size=11.5, color=C["text"]),
        margin        = dict(t=72, b=68, l=82, r=36),
        height        = 520,
        legend        = dict(
            x=0.01, xanchor="left",
            y=0.99, yanchor="top",     # dentro do plot → não comprime o layout
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(size=10.5),
            tracegroupgap=4,
        ),
        xaxis = dict(showgrid=True, gridcolor=C["grid"], zeroline=False,
                     linecolor="#CBD5E1", linewidth=1, automargin=False),
        yaxis = dict(showgrid=True, gridcolor=C["grid"], zeroline=False,
                     linecolor="#CBD5E1", linewidth=1, automargin=False),
    )
    d.update(kw)
    return d


def scatter_exp(x, y, custom, hover_tmpl, err_y=None, name="Pontos experimentais",
                mode="markers"):
    """Marcadores experimentais com estilo uniforme."""
    trace = go.Scatter(
        x=x, y=y, mode=mode, name=name,
        marker=dict(color=C["coral"], size=11,
                    line=dict(color="white", width=2)),
        customdata=custom,
        hovertemplate=hover_tmpl,
    )
    if err_y is not None:
        trace.error_y = dict(type="data", array=err_y, visible=True,
                             color=C["coral"], thickness=1.5, width=5)
    return trace


def ref_line(x, y_val, name, dash="dot"):
    """Linha de referência horizontal."""
    return go.Scatter(
        x=x, y=[y_val, y_val], mode="lines", name=name,
        line=dict(color=C["ref"], width=1.8, dash=dash),
        hovertemplate=f"{name} = {y_val}<extra></extra>",
    )


# ── Processar dados ───────────────────────────────────────────────────────────
T_L_mean, T_L_std, T_L_str = period_stats(raw10T_L)
g_exp   = calc_g(T, L)                          # usa T original (pré-calculado)
g_dev_L = pct_dev(g_exp)
T_err_L = np.array([np.std([v/10 for v in r]) for r in raw10T_L])

T_ang_mean, T_ang_std, T_ang_str = period_stats(raw10T_ang)
g_ang    = calc_g(T_ang_mean, L_ANG)
g_ang_err_arr = g_err(T_ang_mean, T_ang_std, L_ANG)
g_dev_ang = pct_dev(g_ang)

g_medio = float(np.mean(g_exp))

L_fit = np.linspace(0.18, 0.82, 300)
T_fit = 2 * np.pi * np.sqrt(L_fit / g_medio)

# ── Figura 1 · T × L ─────────────────────────────────────────────────────────
fig1 = go.Figure([
    go.Scatter(
        x=L_fit, y=T_fit, mode="lines",
        name=f"Curva teórica  (ḡ = {g_medio:.4f} m/s²)",
        line=dict(color=C["primary"], width=2.5),
        hovertemplate="<b>Teórico</b><br>L = %{x:.3f} m<br>T = %{y:.3f} s<extra></extra>",
    ),
    scatter_exp(
        x=L.tolist(), y=T.tolist(),
        mode="lines+markers",
        custom=list(zip(
            T_L_str,
            [f"{e:.4f}" for e in T_err_L],
            [f"{g:.4f}" for g in g_exp],
            [f"{d:.3f}" for d in g_dev_L],
        )),
        err_y=T_err_L.tolist(),
        hover_tmpl=(
            "<b>Ponto experimental</b><br>"
            "L = %{x:.2f} m<br>"
            "T̄ = %{y:.3f} s<br>"
            "Medidas (s): %{customdata[0]}<br>"
            "σ(T) = ± %{customdata[1]} s<br>"
            "g = %{customdata[2]} m/s²<br>"
            "Δg / g_ref = %{customdata[3]} %<extra></extra>"
        ),
    ),
])
fig1.update_layout(**base_layout(
    title=dict(text="Período T × Comprimento L  (θ = 20°)", x=0.5,
               font=dict(size=13.5, color=C["navy"])),
    xaxis_title="Comprimento  L  (m)",
    yaxis_title="Período  T  (s)",
    yaxis_range=[0.85, 2.05],
))

# ── Figura 2 · g × L ─────────────────────────────────────────────────────────
x_ext = [float(L.min()) - 0.03, float(L.max()) + 0.03]
fig2 = go.Figure([
    go.Scatter(
        x=x_ext, y=[g_medio]*2, mode="lines",
        name=f"ḡ exp = {g_medio:.4f} m/s²",
        line=dict(color=C["primary"], width=2.5),
        hovertemplate=f"ḡ = {g_medio:.4f} m/s²<extra></extra>",
    ),
    ref_line(x_ext, G_REF, f"g ref (SP) = {G_REF:.3f} m/s²"),
    scatter_exp(
        x=L.tolist(), y=g_exp.tolist(),
        mode="lines+markers",
        name="g por ponto",
        custom=list(zip(
            [f"{t:.3f}" for t in T],
            [f"{d:.3f}" for d in g_dev_L],
        )),
        hover_tmpl=(
            "<b>g experimental</b><br>"
            "L = %{x:.2f} m<br>"
            "g = %{y:.4f} m/s²<br>"
            "T̄ = %{customdata[0]} s<br>"
            "Δg / g_ref = %{customdata[1]} %<extra></extra>"
        ),
    ),
])
fig2.update_layout(**base_layout(
    title=dict(text="Gravidade g × Comprimento L  (θ = 20°)", x=0.5,
               font=dict(size=13.5, color=C["navy"])),
    xaxis_title="Comprimento  L  (m)",
    yaxis_title="g  (m/s²)",
    yaxis_range=[9.55, 10.00],
))

# ── Figura 3 · g × θ ─────────────────────────────────────────────────────────
x_ext_ang = [int(ANG.min()) - 6, int(ANG.max()) + 6]
fig3 = go.Figure([
    ref_line(x_ext_ang, G_REF, f"g ref (SP) = {G_REF:.3f} m/s²"),
    go.Scatter(
        x=ANG.tolist(), y=g_ang.tolist(),
        mode="lines+markers",
        name="g calculado por ângulo",
        line=dict(color=C["coral"], width=2),
        marker=dict(color=C["coral"], size=11, line=dict(color="white", width=2)),
        error_y=dict(type="data", array=g_ang_err_arr.tolist(),
                     visible=True, color=C["coral"], thickness=1.5, width=5),
        customdata=list(zip(
            T_ang_str,
            [f"{d:.2f}" for d in g_dev_ang],
        )),
        hovertemplate=(
            "<b>g experimental</b><br>"
            "θ = %{x}°<br>"
            "g = %{y:.4f} m/s²<br>"
            "Medidas T (s): %{customdata[0]}<br>"
            "Δg / g_ref = %{customdata[1]} %<extra></extra>"
        ),
    ),
])
fig3.update_layout(**base_layout(
    title=dict(text="Gravidade g × Ângulo θ  (L = 0,70 m)", x=0.5,
               font=dict(size=13.5, color=C["navy"])),
    xaxis_title="Ângulo  θ  (°)",
    yaxis_title="g  (m/s²)",
    yaxis_range=[7.20, 10.30],
))

# ── HTML ──────────────────────────────────────────────────────────────────────
html1 = fig1.to_html(full_html=False, include_plotlyjs=False, div_id="plot1")
html2 = fig2.to_html(full_html=False, include_plotlyjs=False, div_id="plot2")
html3 = fig3.to_html(full_html=False, include_plotlyjs=False, div_id="plot3")

# Cards de estatísticas
g_medio_dev = abs(g_medio - G_REF) / G_REF * 100
STATS = [
    ("ḡ experimental",    f"{g_medio:.4f}",  "m/s²", "θ = 20° · média 5 pontos"),
    ("g referência (SP)", f"{G_REF:.3f}",    "m/s²", "IBGE / geodésico"),
    ("Desvio ḡ vs g_ref", f"{g_medio_dev:.3f}", "%",  "acurácia global"),
    ("g a θ = 20°",       f"{float(g_ang[0]):.4f}", "m/s²",
     f"Δ = {float(g_dev_ang[0]):.2f}% de g_ref"),
]

def stat_card(label, value, unit, sub):
    return f"""
      <div class="stat">
        <span class="stat-num">{value}<span class="stat-unit"> {unit}</span></span>
        <span class="stat-label">{label}</span>
        <span class="stat-sub">{sub}</span>
      </div>"""

stats_html = "".join(stat_card(*s) for s in STATS)

# Pendulum SVG icon
ICON_SVG = """
<svg width="38" height="44" viewBox="0 0 38 44" fill="none" xmlns="http://www.w3.org/2000/svg">
  <line x1="4" y1="6" x2="34" y2="6" stroke="#7DD3FC" stroke-width="2.2" stroke-linecap="round"/>
  <line x1="19" y1="6" x2="28" y2="36" stroke="#7DD3FC" stroke-width="1.6" stroke-linecap="round"/>
  <line x1="19" y1="6" x2="19" y2="33" stroke="#334155" stroke-width="1.2" stroke-dasharray="2.5 3" stroke-linecap="round"/>
  <circle cx="28" cy="39" r="5" fill="#E8603C"/>
  <circle cx="28" cy="39" r="2.5" fill="#F97316" opacity="0.6"/>
</svg>"""

html_full = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pêndulo Simples — Experimento 8</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    :root {{
      --navy:   #0D1B2A;
      --blue:   #1E6A9B;
      --coral:  #E8603C;
      --slate:  #64748B;
      --sky:    #7DD3FC;
      --bg:     #EEF2F7;
      --card:   #FFFFFF;
      --border: #CBD5E1;
      --mono:   'IBM Plex Mono', monospace;
      --sans:   'Inter', sans-serif;
    }}
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    body {{
      font-family: var(--sans);
      background: var(--bg);
      color: #1E293B;
      min-height: 100vh;
    }}

    /* ── Header ── */
    header {{
      background: var(--navy);
      padding: 1.6rem 2rem;
      display: flex;
      align-items: center;
      gap: 1.2rem;
    }}
    .hdr-right {{ display: flex; flex-direction: column; gap: 4px; }}
    .hdr-right h1 {{
      font-size: 1.2rem; font-weight: 600;
      color: #F1F5F9; letter-spacing: 0.01em;
    }}
    .hdr-right p {{
      font-family: var(--mono);
      font-size: 0.78rem;
      color: #94A3B8;
    }}
    .hdr-badge {{
      margin-left: auto;
      font-family: var(--mono);
      font-size: 0.75rem;
      background: #1E3A5F;
      color: var(--sky);
      padding: 5px 12px;
      border-radius: 4px;
      white-space: nowrap;
      border: 1px solid #2563EB44;
    }}

    /* ── Stats bar ── */
    .stats-bar {{
      background: #0A1628;
      border-bottom: 2px solid #1E3A5F;
      display: flex;
      flex-wrap: wrap;
    }}
    .stat {{
      flex: 1;
      min-width: 160px;
      padding: 1rem 1.5rem;
      border-right: 1px solid #1E3A5F;
      display: flex; flex-direction: column; gap: 3px;
      transition: background 0.15s;
    }}
    .stat:last-child {{ border-right: none; }}
    .stat:hover {{ background: #112036; }}
    .stat-num {{
      font-family: var(--mono);
      font-size: 1.15rem; font-weight: 600;
      color: var(--sky);
      letter-spacing: -0.01em;
    }}
    .stat-unit {{
      font-size: 0.8rem; font-weight: 400;
      color: #7DD3FC99;
    }}
    .stat-label {{
      font-size: 0.76rem; font-weight: 500;
      color: #CBD5E1;
    }}
    .stat-sub {{
      font-family: var(--mono);
      font-size: 0.68rem;
      color: #64748B;
    }}

    /* ── Main ── */
    main {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 2rem 1.5rem 3rem;
    }}

    /* ── Tab nav ── */
    .tab-nav {{
      display: flex;
      gap: 2px;
      margin-bottom: 1.2rem;
      border-bottom: 2px solid var(--border);
    }}
    .tab-btn {{
      padding: 9px 22px;
      font-family: var(--mono);
      font-size: 0.83rem; font-weight: 600;
      letter-spacing: 0.04em;
      cursor: pointer; border: none;
      background: transparent;
      color: var(--slate);
      border-bottom: 3px solid transparent;
      margin-bottom: -2px;
      transition: color 0.15s, border-color 0.15s;
    }}
    .tab-btn:hover  {{ color: var(--blue); }}
    .tab-btn.active {{
      color: var(--blue);
      border-bottom-color: var(--blue);
    }}

    /* ── Chart card ── */
    .chart-wrap {{
      display: none;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem 1rem 0.5rem;
      box-shadow: 0 1px 4px rgba(0,0,0,0.07), 0 4px 16px rgba(0,0,0,0.04);
      animation: fadeUp 0.2s ease;
    }}
    .chart-wrap.active {{ display: block; }}

    @keyframes fadeUp {{
      from {{ opacity: 0; transform: translateY(6px); }}
      to   {{ opacity: 1; transform: none; }}
    }}

    /* ── Footer ── */
    footer {{
      text-align: center;
      font-family: var(--mono);
      font-size: 0.72rem;
      color: var(--slate);
      padding: 1.2rem;
      border-top: 1px solid var(--border);
    }}

    @media (max-width: 640px) {{
      .stats-bar {{ flex-direction: column; }}
      .stat       {{ border-right: none; border-bottom: 1px solid #1E3A5F; }}
      .hdr-badge  {{ display: none; }}
    }}
  </style>
</head>
<body>

<header>
  {ICON_SVG}
  <div class="hdr-right">
    <h1>Pêndulo Simples — Experimento 8</h1>
    <p>Medição experimental de g  ·  São Paulo, BR  ·  g_ref = {G_REF} m/s²</p>
  </div>
  <div class="hdr-badge">θ_ref = 20° · L = 0,29 – 0,70 m</div>
</header>

<div class="stats-bar">
  {stats_html}
</div>

<main>
  <nav class="tab-nav" role="tablist" aria-label="Gráficos">
    <button class="tab-btn active" onclick="show('c1', this)" role="tab">T &times; L</button>
    <button class="tab-btn" onclick="show('c2', this)" role="tab">g &times; L</button>
    <button class="tab-btn" onclick="show('c3', this)" role="tab">g &times; &theta;</button>
  </nav>

  <div id="c1" class="chart-wrap active">{html1}</div>
  <div id="c2" class="chart-wrap">{html2}</div>
  <div id="c3" class="chart-wrap">{html3}</div>
</main>

<footer>
  Experimento 8 · Pêndulo Simples · Física Experimental &nbsp;|&nbsp;
  g_ref (São Paulo) = {G_REF} m/s²
</footer>

<script>
function show(id, btn) {{
  document.querySelectorAll('.chart-wrap').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b  => b.classList.remove('active'));
  const wrap = document.getElementById(id);
  wrap.classList.add('active');
  btn.classList.add('active');
  const plot = wrap.querySelector('.plotly-graph-div');
  if (plot) Plotly.Plots.resize(plot);
}}
</script>
</body>
</html>"""

OUT = "pendulo4.html"
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html_full)

print(f"✓ Salvo em {OUT}")
print(f"  ḡ médio: {g_medio:.4f} m/s²")
print(f"  Desvio: {g_medio_dev:.3f}%")