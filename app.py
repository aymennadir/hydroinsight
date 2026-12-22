"""
Application Streamlit — Pipeline Big Data : Analyse des Précipitations et Barrages
Backend : Apache Spark  |  Source : data.gov.ma
"""
import os
import json
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
RESULTS_DIR = os.path.join(PROCESSED_DIR, 'spark_results')

# ─── palette & theme tokens ────────────────────────────────────────────
PRIMARY   = "#0C4A6E"
ACCENT    = "#0EA5E9"
ACCENT2   = "#38BDF8"
SUCCESS   = "#10B981"
WARNING   = "#F59E0B"
DANGER    = "#EF4444"
SURFACE   = "#F8FAFC"
SURFACE2  = "#F1F5F9"
TEXT      = "#0F172A"
TEXT_MUT  = "#64748B"
CARD_BG   = "#FFFFFF"
BORDER    = "#E2E8F0"
CHART_TEXT = "#E2E8F0"

SEASON_COLORS = {"Hiver": "#3B82F6", "Printemps": "#22C55E", "Été": "#F59E0B", "Automne": "#EF4444"}
MOIS_LABELS = {1:'Jan',2:'Fév',3:'Mar',4:'Avr',5:'Mai',6:'Juin',7:'Juil',8:'Aoû',9:'Sep',10:'Oct',11:'Nov',12:'Déc'}
CLUSTER_NAMES = {0: "Modéré", 1: "Sec", 2: "Très humide", 3: "Humide"}
CLUSTER_COLORS = {0: "#3B82F6", 1: "#F59E0B", 2: "#8B5CF6", 3: "#22C55E"}

_BASE_LAYOUT = dict(
    font=dict(family="Inter, system-ui, sans-serif", color=CHART_TEXT, size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=40, r=20, t=50, b=40),
    colorway=[ACCENT, "#8B5CF6", SUCCESS, WARNING, DANGER, "#EC4899", "#14B8A6"],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=CHART_TEXT)),
    hoverlabel=dict(bgcolor="#1E293B", font_size=12, font_color=CHART_TEXT),
)

def apply_theme(fig):
    fig.update_layout(**_BASE_LAYOUT)
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    return fig

st.set_page_config(page_title="HydroInsight — Big Data Pipeline", page_icon="H", layout="wide")

# ─── global CSS ─────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', system-ui, sans-serif; }}
.block-container {{ padding-top: 1.5rem; max-width: 1280px; }}

/* sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {PRIMARY} 0%, #0369A1 100%);
}}
section[data-testid="stSidebar"] * {{ color: #E0F2FE !important; }}
section[data-testid="stSidebar"] .stRadio label:hover {{ background: rgba(255,255,255,.08); border-radius: 6px; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.15); }}

/* hero banner */
.hero {{ text-align:center; padding:2.5rem 1rem 2rem; margin-bottom:1.5rem;
         background:linear-gradient(135deg,{PRIMARY} 0%,#0369A1 50%,{ACCENT} 100%);
         border-radius:16px; color:white; }}
.hero h1 {{ font-size:2.2rem; font-weight:800; margin:0 0 .4rem; letter-spacing:-.02em; }}
.hero p  {{ font-size:1rem; opacity:.85; margin:0; }}

/* kpi row */
.kpi-row {{ display:flex; gap:1rem; flex-wrap:wrap; margin:1.5rem 0; }}
.kpi {{ flex:1; min-width:160px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12);
        border-radius:12px; padding:1.1rem 1.2rem; }}
.kpi .label {{ font-size:.75rem; font-weight:600; text-transform:uppercase;
              letter-spacing:.04em; color:{CHART_TEXT}; opacity:.7; margin-bottom:.25rem; }}
.kpi .value {{ font-size:1.65rem; font-weight:700; color:{CHART_TEXT}; line-height:1.2; }}
.kpi .sub   {{ font-size:.8rem; color:{CHART_TEXT}; opacity:.6; margin-top:.15rem; }}
.kpi.accent {{ border-left:4px solid {ACCENT}; }}
.kpi.success {{ border-left:4px solid {SUCCESS}; }}
.kpi.warn {{ border-left:4px solid {WARNING}; }}
.kpi.danger {{ border-left:4px solid {DANGER}; }}

/* section title */
.sec-title {{ font-size:1.25rem; font-weight:700; color:{ACCENT}; margin:2rem 0 .8rem;
              padding-bottom:.4rem; border-bottom:2px solid {ACCENT}; display:inline-block; }}

/* alert bars */
.alert-bar {{ display:flex; align-items:center; gap:1rem; padding:.75rem 1rem; margin:.4rem 0;
              border-radius:8px; font-size:.9rem; }}
.alert-bar.ok   {{ background:rgba(16,185,129,.12); border-left:4px solid {SUCCESS}; }}
.alert-bar.warn {{ background:rgba(245,158,11,.12); border-left:4px solid {WARNING}; }}
.alert-bar.crit {{ background:rgba(239,68,68,.12); border-left:4px solid {DANGER}; }}
.alert-bar .name {{ font-weight:600; min-width:180px; color:{CHART_TEXT}; }}
.alert-bar .val  {{ color:{CHART_TEXT}; opacity:.75; }}

/* pipeline card */
.pipe-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:.8rem; margin:1.2rem 0; }}
.pipe-card {{ background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12); border-radius:10px;
              padding:1rem; text-align:center; transition:box-shadow .2s; }}
.pipe-card:hover {{ box-shadow:0 4px 12px rgba(0,0,0,.2); }}
.pipe-card .icon {{ font-size:1.6rem; margin-bottom:.3rem; }}
.pipe-card .tech {{ font-size:.7rem; color:{ACCENT}; font-weight:600; text-transform:uppercase;
                    letter-spacing:.04em; margin-bottom:.15rem; }}
.pipe-card .desc {{ font-size:.82rem; color:{CHART_TEXT}; opacity:.7; }}

/* gauge label */
.gauge-wrap {{ text-align:center; }}
.gauge-wrap .g-label {{ font-size:.8rem; font-weight:600; color:{CHART_TEXT}; opacity:.7; margin-top:-.5rem; }}

/* reco cards */
.reco-card {{ background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12);
              border-radius:12px; padding:1.2rem; height:100%; }}
.reco-card .reco-title {{ font-size:1rem; font-weight:700; margin-bottom:.5rem; color:{ACCENT}; }}
.reco-card .reco-body {{ font-size:.85rem; color:{CHART_TEXT}; opacity:.8; line-height:1.5; }}

/* source box */
.source-box {{ margin-top:1.5rem; padding:1rem 1.2rem; background:rgba(255,255,255,.05);
               border:1px solid rgba(255,255,255,.12); border-radius:10px; font-size:.85rem; color:{CHART_TEXT}; opacity:.8; }}
</style>
""", unsafe_allow_html=True)


# ─── data loader ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    d = {}
    for key, fname in [('pluie','pluie_tachfine.csv'),('barrages','barrages_tensift.csv'),
                        ('features','pluie_features.csv')]:
        p = os.path.join(PROCESSED_DIR, fname)
        if os.path.exists(p):
            d[key] = pd.read_csv(p, parse_dates=['date'])
    for key in ['pluie_mensuelle','pluie_annuelle','pluie_saisonniere','barrages_stats','clustering_results']:
        fname = key if key != 'clustering_results' else 'clustering_results'
        p = os.path.join(RESULTS_DIR, f'{fname}.csv')
        if os.path.exists(p):
            d[key] = pd.read_csv(p)
    p = os.path.join(RESULTS_DIR, 'ml_results.json')
    if os.path.exists(p):
        with open(p) as f:
            d['ml_results'] = json.load(f)
    return d


def kpi(label, value, sub="", style="accent"):
    return f'<div class="kpi {style}"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : ACCUEIL
# ═════════════════════════════════════════════════════════════════════════
def page_accueil(data):
    st.markdown("""
    <div class="hero">
        <h1>HydroInsight</h1>
        <p>Pipeline Big Data — Analyse des précipitations et gestion des ressources en eau</p>
    </div>""", unsafe_allow_html=True)

    if 'pluie' in data:
        df = data['pluie']
        pluie_moy = df['pluie_mm'].mean()
        pluie_max = df['pluie_mm'].max()
        jours_pluie_pct = (df['pluie_mm'] > 0).mean() * 100
        y_min, y_max = df['date'].dt.year.min(), df['date'].dt.year.max()

        html = '<div class="kpi-row">'
        html += kpi("Enregistrements", f"{len(df):,}", "données journalières")
        html += kpi("Période", f"{y_min} — {y_max}", f"{y_max - y_min + 1} années", "accent")
        html += kpi("Pluie moy / jour", f"{pluie_moy:.2f} mm", f"Max: {pluie_max:.0f} mm", "success")
        html += kpi("Jours pluvieux", f"{jours_pluie_pct:.1f}%", f"sur {len(df):,} jours", "warn")
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    if 'barrages' in data:
        db = data['barrages']
        taux_moy = db['taux_remplissage'].mean()
        nb = db['barrage'].nunique()
        html = '<div class="kpi-row">'
        html += kpi("Barrages surveillés", str(nb), "Bassin du Tensift", "accent")
        html += kpi("Taux remplissage moy.", f"{taux_moy:.1f}%",
                     "Août — Oct 2026", "success" if taux_moy > 70 else "warn")
        html += '</div>'
        st.markdown(html, unsafe_allow_html=True)

    st.markdown('<div class="sec-title">Architecture du Pipeline</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="pipe-grid">
        <div class="pipe-card"><div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">1</div><div class="tech">Python + API</div>
             <div class="desc">Collecte depuis data.gov.ma</div></div>
        <div class="pipe-card"><div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">2</div><div class="tech">Structured Streaming</div>
             <div class="desc">Ingestion en temps réel simulée</div></div>
        <div class="pipe-card"><div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">3</div><div class="tech">Spark SQL</div>
             <div class="desc">Nettoyage, agrégations, features</div></div>
        <div class="pipe-card"><div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">4</div><div class="tech">Spark MLlib</div>
             <div class="desc">Régression, Classification, Clustering</div></div>
        <div class="pipe-card"><div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">5</div><div class="tech">Streamlit + Plotly</div>
             <div class="desc">Dashboard décisionnel interactif</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="source-box">
        <strong style="color:{ACCENT};">Source des données :</strong>
        <a href="https://data.gov.ma/data/fr/dataset/pluie-journaliere-du-barrage-y-b-tachfine-1967-2024"
           target="_blank" style="color:{ACCENT};">Pluie journalière Tachfine</a> &nbsp;|&nbsp;
        <a href="https://data.gov.ma/data/fr/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift"
           target="_blank" style="color:{ACCENT};">Barrages du Tensift</a>
        &nbsp;&mdash;&nbsp; Portail national des données ouvertes du Maroc
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : EXPLORATION
# ═════════════════════════════════════════════════════════════════════════
def page_exploration(data):
    st.markdown('<div class="sec-title">Exploration des données pluviométriques</div>', unsafe_allow_html=True)

    if 'pluie' not in data:
        st.error("Données non disponibles."); return

    df = data['pluie'].copy()

    tab1, tab2, tab3 = st.tabs(["Séries temporelles", "Analyse mensuelle & saisonnière", "Données brutes"])

    # ── tab 1: time series ──────────────────────────────────────────────
    with tab1:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08,
                            row_heights=[.65, .35],
                            subplot_titles=["Precipitations journalieres — Station Tachfine",
                                            "Moyenne mobile 30 jours"])
        fig.add_trace(go.Bar(x=df['date'], y=df['pluie_mm'], marker_color=ACCENT,
                             opacity=.6, name="Pluie (mm)", showlegend=False), row=1, col=1)
        rolling = df.set_index('date')['pluie_mm'].rolling(30).mean()
        fig.add_trace(go.Scatter(x=rolling.index, y=rolling.values,
                                 line=dict(color=DANGER, width=2), name="Moy. 30j"), row=2, col=1)
        fig.update_layout(height=520, **_BASE_LAYOUT)
        fig.update_annotations(font=dict(size=15, color=CHART_TEXT))
        fig.update_xaxes(tickfont=dict(size=12, color=CHART_TEXT))
        fig.update_yaxes(title=dict(font=dict(size=13, color=CHART_TEXT)), tickfont=dict(size=12, color=CHART_TEXT))
        fig.update_yaxes(title_text="mm", row=1, col=1)
        fig.update_yaxes(title_text="mm", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)

        if 'pluie_annuelle' in data:
            df_ann = data['pluie_annuelle']
            mean_v = df_ann['pluie_annuelle_totale'].mean()
            colors = [SUCCESS if v >= mean_v else WARNING if v >= mean_v*.7 else DANGER
                      for v in df_ann['pluie_annuelle_totale']]
            fig2 = go.Figure(go.Bar(x=df_ann['annee_hydrologique'], y=df_ann['pluie_annuelle_totale'],
                                    marker_color=colors, text=df_ann['pluie_annuelle_totale'].round(0),
                                    textposition='outside', textfont_size=11))
            fig2.add_hline(y=mean_v, line_dash="dash", line_color=DANGER, line_width=1.5,
                           annotation_text=f"Moyenne : {mean_v:.0f} mm",
                           annotation_font_color=DANGER, annotation_font_size=13)
            fig2.update_layout(
                title=dict(text="Cumul annuel des precipitations par annee hydrologique",
                           font=dict(size=16, color=CHART_TEXT)),
                height=400, **_BASE_LAYOUT)
            fig2.update_xaxes(title=dict(text="Annee hydrologique", font=dict(size=13, color=CHART_TEXT)),
                              tickfont=dict(size=11, color=CHART_TEXT), tickangle=-45)
            fig2.update_yaxes(title=dict(text="mm", font=dict(size=13, color=CHART_TEXT)),
                              tickfont=dict(size=12, color=CHART_TEXT))
            st.plotly_chart(fig2, use_container_width=True)

    # ── tab 2: monthly & seasonal ──────────────────────────────────────
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            monthly = df.groupby('mois')['pluie_mm'].agg(['mean','sum','max']).reset_index()
            monthly['label'] = monthly['mois'].map(MOIS_LABELS)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=monthly['label'], y=monthly['mean'], name="Moyenne",
                                 marker_color=ACCENT))
            fig.add_trace(go.Scatter(x=monthly['label'], y=monthly['max'], name="Max",
                                     mode='markers+lines', marker=dict(color=DANGER, size=7),
                                     line=dict(dash='dot', color=DANGER)))
            fig.update_layout(title="Pluie par mois (moy. & max journalier)", height=380,
                              **_BASE_LAYOUT)
            fig.update_yaxes(title_text="mm")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            if 'pluie_saisonniere' in data:
                ds = data['pluie_saisonniere']
                fig = go.Figure(go.Pie(
                    labels=ds['saison'], values=ds['pluie_totale'],
                    marker=dict(colors=[SEASON_COLORS.get(s, ACCENT) for s in ds['saison']]),
                    hole=.45, textinfo='label+percent', textfont_size=13,
                    hovertemplate="%{label}<br>%{value:.0f} mm<br>%{percent}<extra></extra>"
                ))
                fig.update_layout(title="Répartition saisonnière", height=380,
                                  showlegend=False, **_BASE_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)

        if 'pluie_mensuelle' in data:
            dm = data['pluie_mensuelle'].copy()
            dm['mois_label'] = dm['mois'].map(MOIS_LABELS)
            fig = px.density_heatmap(dm, x='mois_label', y='annee_hydrologique',
                                     z='pluie_totale', color_continuous_scale='YlGnBu',
                                     labels={'pluie_totale':'Pluie (mm)',
                                             'mois_label':'Mois',
                                             'annee_hydrologique':'Année'})
            fig.update_layout(title="Heatmap : Pluie mensuelle par année", height=500,
                              **_BASE_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

    # ── tab 3: raw data ────────────────────────────────────────────────
    with tab3:
        c1, c2 = st.columns([1, 3])
        with c1:
            annees = sorted(df['annee_hydrologique'].unique())
            sel = st.selectbox("Année hydrologique", annees, index=len(annees)-1)
        filtered = df[df['annee_hydrologique'] == sel]
        with c2:
            st.caption(f"{len(filtered)} enregistrements — {sel}")
        st.dataframe(filtered, use_container_width=True, height=420)


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : BARRAGES
# ═════════════════════════════════════════════════════════════════════════
def page_barrages(data):
    st.markdown('<div class="sec-title">Situation des barrages — Bassin du Tensift</div>', unsafe_allow_html=True)

    if 'barrages' not in data:
        st.error("Données non disponibles."); return

    df = data['barrages'].copy()

    # ── alerts ──────────────────────────────────────────────────────────
    latest = df.sort_values('date').groupby('barrage').last().reset_index()
    alert_html = ""
    for _, r in latest.sort_values('taux_remplissage').iterrows():
        t = r['taux_remplissage']
        cls = "crit" if t < 50 else ("warn" if t < 70 else "ok")
        icon = {"crit":"🔴","warn":"🟡","ok":"🟢"}[cls]
        alert_html += (f'<div class="alert-bar {cls}">'
                       f'<span>{icon}</span>'
                       f'<span class="name">{r["barrage"]}</span>'
                       f'<span class="val">Réserve : {r["reserve_mm3"]:.1f} Mm³</span>'
                       f'<span class="val">Taux : <strong>{t:.1f}%</strong></span></div>')
    st.markdown(alert_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── gauges ──────────────────────────────────────────────────────────
    cols = st.columns(len(latest))
    for col, (_, r) in zip(cols, latest.iterrows()):
        t = r['taux_remplissage']
        gauge_color = SUCCESS if t >= 70 else (WARNING if t >= 50 else DANGER)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=t, number=dict(suffix="%", font_size=28),
            gauge=dict(axis=dict(range=[0, 100], tickwidth=1, dtick=25),
                       bar=dict(color=gauge_color, thickness=.7),
                       bgcolor="rgba(255,255,255,.08)",
                       steps=[dict(range=[0,50], color="rgba(239,68,68,.15)"),
                              dict(range=[50,70], color="rgba(245,158,11,.15)"),
                              dict(range=[70,100], color="rgba(16,185,129,.15)")],
                       threshold=dict(line=dict(color=DANGER, width=2), thickness=.75, value=50))
        ))
        fig.update_layout(height=200, margin=dict(l=25,r=25,t=30,b=10),
                          paper_bgcolor="rgba(0,0,0,0)")
        with col:
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f'<div class="gauge-wrap"><div class="g-label">{r["barrage"]}</div></div>',
                        unsafe_allow_html=True)

    # ── time series ─────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(df, x='date', y='reserve_mm3', color='barrage',
                      labels={'reserve_mm3':'Réserve (Mm³)', 'date':'Date'})
        fig.update_layout(title="Évolution des réserves", height=380, **_BASE_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.line(df, x='date', y='taux_remplissage', color='barrage',
                      labels={'taux_remplissage':'Taux (%)', 'date':'Date'})
        fig.update_layout(title="Évolution du taux de remplissage", height=380, **_BASE_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    if 'barrages_stats' in data:
        ds = data['barrages_stats']
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ds['barrage'], y=ds['capacite'], name='Capacité',
                             marker_color=ACCENT2, opacity=.5))
        fig.add_trace(go.Bar(x=ds['barrage'], y=ds['reserve_max'], name='Réserve max',
                             marker_color=ACCENT))
        fig.add_trace(go.Bar(x=ds['barrage'], y=ds['reserve_moyenne'], name='Réserve moy.',
                             marker_color=PRIMARY))
        fig.add_trace(go.Bar(x=ds['barrage'], y=ds['reserve_min'], name='Réserve min',
                             marker_color=WARNING))
        fig.update_layout(title="Comparaison des niveaux par barrage",
                          barmode='group', height=400, **_BASE_LAYOUT)
        fig.update_yaxes(title_text="Mm³")
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : STREAMING
# ═════════════════════════════════════════════════════════════════════════
def page_streaming(data):
    st.markdown('<div class="sec-title">Spark Structured Streaming — Ingestion simulee</div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div class="reco-card" style="border-left:4px solid {ACCENT};">
        <div class="reco-title">Principe du Structured Streaming</div>
        <div class="reco-body">
            Les donnees de pluie sont decoupees en micro-batches (fichiers CSV) et deposees
            progressivement dans un repertoire d'entree. Spark Structured Streaming lit ce
            repertoire en continu (<code>readStream</code>), applique des agregations
            (groupBy mois/annee, somme, comptage) et ecrit les resultats dans un repertoire
            de sortie en mode <strong>complete</strong>. Un checkpoint garantit la tolerance
            aux pannes et le traitement exactly-once.
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Mode", "File Source (CSV)")
    with col2:
        st.metric("Trigger", "5 secondes")
    with col3:
        st.metric("Output Mode", "Complete")

    # architecture diagram
    st.markdown(f"""
    <div style="margin:1.5rem 0;">
        <div class="sec-title">Architecture du flux</div>
    </div>""", unsafe_allow_html=True)

    steps = [
        ("Producteur", "simulate_stream()", "Decoupe le CSV source en micro-batches de 50-100 lignes"),
        ("Repertoire d'entree", "data/stream_input/", "Chaque batch est un fichier CSV depose avec un delai"),
        ("readStream", "spark.readStream.csv()", "Spark surveille le repertoire et lit les nouveaux fichiers"),
        ("Agregation", "groupBy + agg", "Somme pluie_mm et comptage par annee/mois en streaming"),
        ("writeStream", "format('csv')", "Resultats ecrits avec checkpoint pour tolerance aux pannes"),
    ]
    grid_html = '<div class="pipe-grid">'
    for i, (title, tech, desc) in enumerate(steps, 1):
        grid_html += f"""<div class="pipe-card">
            <div class="icon" style="font-size:1.2rem; font-weight:700; color:{ACCENT};">{i}</div>
            <div class="tech">{tech}</div>
            <div style="font-weight:600; color:{CHART_TEXT}; font-size:.9rem; margin:.3rem 0;">{title}</div>
            <div class="desc">{desc}</div>
        </div>"""
    grid_html += '</div>'
    st.markdown(grid_html, unsafe_allow_html=True)

    # show code
    st.markdown(f"""
    <div style="margin:1.5rem 0;">
        <div class="sec-title">Code du Streaming</div>
    </div>""", unsafe_allow_html=True)

    tab_prod, tab_cons = st.tabs(["Producteur (simulate_stream)", "Consommateur (readStream)"])

    with tab_prod:
        st.code("""
def simulate_stream(batch_size=50, delay=0.5):
    df = pd.read_csv('data/processed/pluie_tachfine.csv')
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        batch.to_csv(f'data/stream_input/batch_{batch_num:04d}.csv',
                     index=False)
        time.sleep(delay)  # simule le delai d'arrivee
        """, language="python")

    with tab_cons:
        st.code("""
schema = StructType([
    StructField("date", StringType()),
    StructField("station", StringType()),
    StructField("pluie_mm", FloatType()),
    StructField("annee_hydrologique", StringType()),
    StructField("mois", IntegerType()),
    StructField("jour", IntegerType()),
])

stream_df = (
    spark.readStream
    .option("header", "true")
    .schema(schema)
    .csv("data/stream_input/")
)

agg_df = (
    stream_df
    .groupBy("annee_hydrologique", "mois")
    .agg(sum("pluie_mm").alias("pluie_totale_mm"),
         count("*").alias("nb_jours"))
)

query = (
    agg_df.writeStream
    .outputMode("complete")
    .format("csv")
    .option("path", "data/stream_output/")
    .option("checkpointLocation", "data/stream_checkpoint/")
    .trigger(processingTime="5 seconds")
    .start()
)
        """, language="python")

    # show streaming output if available
    stream_out = os.path.join(BASE_DIR, 'data', 'stream_output')
    if os.path.exists(stream_out):
        csv_files = [f for f in os.listdir(stream_out) if f.endswith('.csv')]
        if csv_files:
            st.markdown(f"""
            <div style="margin:1.5rem 0;">
                <div class="sec-title">Resultats du dernier run</div>
            </div>""", unsafe_allow_html=True)
            frames = []
            for f in csv_files:
                try:
                    frames.append(pd.read_csv(os.path.join(stream_out, f)))
                except Exception:
                    pass
            if frames:
                df_stream = pd.concat(frames, ignore_index=True)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Lignes produites", f"{len(df_stream):,}")
                with col2:
                    st.metric("Fichiers de sortie", str(len(csv_files)))
                st.dataframe(df_stream.head(20), use_container_width=True, hide_index=True)

    st.markdown(f"""
    <div class="reco-card" style="border-left:4px solid {WARNING}; margin-top:1.5rem;">
        <div class="reco-title" style="color:{WARNING};">Lancement en local</div>
        <div class="reco-body">
            Pour executer le streaming : <code>cd src && python spark_streaming.py</code><br>
            Le producteur et le consommateur tournent en parallele (threading).
            Les resultats agreges apparaissent dans <code>data/stream_output/</code>.
        </div>
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : MACHINE LEARNING
# ═════════════════════════════════════════════════════════════════════════
def page_ml(data):
    st.markdown('<div class="sec-title">Machine Learning — Spark MLlib</div>', unsafe_allow_html=True)

    if 'ml_results' not in data:
        st.warning("Lancez le pipeline ML d'abord : `python src/spark_ml.py`"); return

    results = data['ml_results']

    tab1, tab2, tab3 = st.tabs(["Régression", "Classification", "Clustering"])

    # ── Régression ──────────────────────────────────────────────────────
    with tab1:
        reg = results.get('regression', {})
        st.markdown(f"""
        <div style="background:rgba(255,255,255,.05); padding:1rem 1.2rem; border-radius:10px;
                    margin-bottom:1rem; border:1px solid rgba(255,255,255,.12); color:{CHART_TEXT};">
            <strong style="color:{ACCENT};">Objectif :</strong> Predire la quantite de pluie journaliere (mm)<br>
            <strong style="color:{ACCENT};">Modele :</strong> Random Forest Regressor — 100 arbres, profondeur max 10
        </div>""", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE", f"{reg.get('RMSE','—')}", "erreur quadratique moyenne")
        c2.metric("MAE", f"{reg.get('MAE','—')}", "erreur absolue moyenne")
        c3.metric("R²", f"{reg.get('R2','—')}", "variance expliquee")

        if 'feature_importance' in reg:
            fi = reg['feature_importance']
            df_fi = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())})
            df_fi = df_fi.sort_values('Importance', ascending=True)
            fig = go.Figure(go.Bar(
                y=df_fi['Feature'], x=df_fi['Importance'], orientation='h',
                marker=dict(color=df_fi['Importance'], colorscale='Tealgrn'),
                text=df_fi['Importance'].apply(lambda v: f"{v:.3f}"),
                textposition='outside', textfont_size=11
            ))
            fig.update_layout(title="Importance des features", height=420, **_BASE_LAYOUT)
            fig.update_xaxes(title_text="Importance")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div style="background:rgba(14,165,233,.08); padding:1rem 1.2rem; border-radius:10px;
                    border-left:4px solid {ACCENT}; color:{CHART_TEXT}; margin-top:.5rem;">
            <strong>Interpretation :</strong> Les variables historiques (pluie des 7 derniers jours, pluie de la veille)
            dominent, confirmant l'autocorrelation temporelle des precipitations. Le R² modeste (0.21)
            est attendu — la pluie est un phenomene chaotique difficile a predire au jour le jour.
        </div>""", unsafe_allow_html=True)

    # ── Classification ──────────────────────────────────────────────────
    with tab2:
        cls = results.get('classification', {})
        st.markdown(f"""
        <div style="background:rgba(255,255,255,.05); padding:1rem 1.2rem; border-radius:10px;
                    margin-bottom:1rem; border:1px solid rgba(255,255,255,.12); color:{CHART_TEXT};">
            <strong style="color:{ACCENT};">Objectif :</strong> Prédire si un jour sera pluvieux ou sec<br>
            <strong style="color:{ACCENT};">Modele :</strong> Random Forest Classifier — 100 arbres, profondeur max 8
        </div>""", unsafe_allow_html=True)

        acc = cls.get('Accuracy', 0)
        f1 = cls.get('F1', 0)
        prec = cls.get('Precision', 0)
        rec = cls.get('Recall', 0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{acc*100:.1f}%" if isinstance(acc, float) and acc <= 1 else str(acc))
        c2.metric("F1-Score", f"{f1*100:.1f}%" if isinstance(f1, float) and f1 <= 1 else str(f1))
        c3.metric("Precision", f"{prec*100:.1f}%" if isinstance(prec, float) and prec <= 1 else str(prec))
        c4.metric("Recall", f"{rec*100:.1f}%" if isinstance(rec, float) and rec <= 1 else str(rec))

        col1, col2 = st.columns(2)
        with col1:
            cm = [[1343, 13], [77, 30]]
            fig = go.Figure(go.Heatmap(
                z=cm, x=['Predit Sec', 'Predit Pluvieux'], y=['Reel Sec', 'Reel Pluvieux'],
                text=[[str(v) for v in row] for row in cm], texttemplate="%{text}",
                textfont_size=20, colorscale='Blues', showscale=False
            ))
            fig.update_layout(title="Matrice de confusion", height=350, **_BASE_LAYOUT)
            fig.update_yaxes(autorange='reversed')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            labels = ['Vrai Negatif (Sec correctement predit)', 'Vrai Positif (Pluie correctement predite)',
                      'Faux Positif', 'Faux Negatif']
            vals = [1343, 30, 13, 77]
            colors_pie = [ACCENT, SUCCESS, WARNING, DANGER]
            fig = go.Figure(go.Pie(labels=labels, values=vals,
                                   marker=dict(colors=colors_pie), hole=.4,
                                   textinfo='label+value', textfont_size=11))
            fig.update_layout(title="Repartition des predictions", height=350,
                              showlegend=False, **_BASE_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div style="background:rgba(14,165,233,.08); padding:1rem 1.2rem; border-radius:10px;
                    border-left:4px solid {ACCENT}; color:{CHART_TEXT}; margin-top:.5rem;">
            <strong>Interpretation :</strong> Le modele atteint 93.8% d'accuracy. Il est tres fiable pour predire
            les jours secs (98.4%) mais plus conservateur pour les jours de pluie, ce qui est normal
            vu le desequilibre des classes (~93% de jours secs dans le dataset).
        </div>""", unsafe_allow_html=True)

    # ── Clustering ──────────────────────────────────────────────────────
    with tab3:
        clust = results.get('clustering', {})
        st.markdown(f"""
        <div style="background:rgba(255,255,255,.05); padding:1rem 1.2rem; border-radius:10px;
                    margin-bottom:1rem; border:1px solid rgba(255,255,255,.12); color:{CHART_TEXT};">
            <strong style="color:{ACCENT};">Objectif :</strong> Identifier des profils pluviometriques mensuels<br>
            <strong style="color:{ACCENT};">Modele :</strong> K-Means (k=4) sur les agregations mensuelles
        </div>""", unsafe_allow_html=True)

        sizes = clust.get('cluster_sizes', {})
        total = sum(sizes.values()) if sizes else 1

        c1, c2 = st.columns(2)
        c1.metric("Score Silhouette", f"{clust.get('silhouette','—')}")
        c2.metric("Nombre de clusters", str(clust.get('k', 4)))

        if sizes:
            cols_clust = st.columns(len(sizes))
            for col, (cid, cnt) in zip(cols_clust, sorted(sizes.items(), key=lambda x: int(x[0]))):
                cname = CLUSTER_NAMES.get(int(cid), f"Cluster {cid}")
                col.metric(cname, str(cnt), f"{cnt*100/total:.0f}% des mois")

        if 'clustering_results' in data:
            dc = data['clustering_results'].copy()
            dc['cluster_name'] = dc['cluster'].map(CLUSTER_NAMES)
            dc['mois_label'] = dc['mois'].map(MOIS_LABELS)
            color_map = {v: CLUSTER_COLORS[k] for k, v in CLUSTER_NAMES.items()}

            col1, col2 = st.columns(2)
            with col1:
                fig = px.scatter(dc, x='pluie_totale', y='jours_pluie', color='cluster_name',
                                 size='pluie_max', size_max=18,
                                 color_discrete_map=color_map,
                                 hover_data=['annee_hydrologique', 'mois_label'],
                                 labels={'pluie_totale':'Pluie totale (mm)',
                                         'jours_pluie':'Jours de pluie',
                                         'cluster_name':'Profil'})
                fig.update_layout(title=dict(text="Profils mensuels par cluster", font=dict(size=16, color=CHART_TEXT)),
                                  height=450, **_BASE_LAYOUT)
                fig.update_xaxes(title=dict(text="Pluie totale (mm)", font=dict(size=13, color=CHART_TEXT)),
                                 tickfont=dict(size=12, color=CHART_TEXT))
                fig.update_yaxes(title=dict(text="Jours de pluie", font=dict(size=13, color=CHART_TEXT)),
                                 tickfont=dict(size=12, color=CHART_TEXT))
                fig.update_layout(legend=dict(font=dict(size=12, color=CHART_TEXT), title=dict(font=dict(size=12, color=CHART_TEXT))))
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                cluster_month = dc.groupby(['mois', 'cluster_name']).size().reset_index(name='count')
                cluster_month['mois_label'] = cluster_month['mois'].map(MOIS_LABELS)
                fig = px.bar(cluster_month, x='mois_label', y='count', color='cluster_name',
                             color_discrete_map=color_map,
                             labels={'count':'Nb occurrences', 'mois_label':'Mois',
                                     'cluster_name':'Profil'})
                fig.update_layout(title=dict(text="Distribution des profils par mois", font=dict(size=16, color=CHART_TEXT)),
                                  height=450, barmode='stack', **_BASE_LAYOUT)
                fig.update_xaxes(title=dict(text="Mois", font=dict(size=13, color=CHART_TEXT)),
                                 tickfont=dict(size=12, color=CHART_TEXT))
                fig.update_yaxes(title=dict(text="Nb occurrences", font=dict(size=13, color=CHART_TEXT)),
                                 tickfont=dict(size=12, color=CHART_TEXT))
                fig.update_layout(legend=dict(font=dict(size=12, color=CHART_TEXT), title=dict(font=dict(size=12, color=CHART_TEXT))))
                st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div style="background:rgba(14,165,233,.08); padding:1rem 1.2rem; border-radius:10px;
                    border-left:4px solid {ACCENT}; color:{CHART_TEXT}; margin-top:.5rem;">
            <strong>Interpretation :</strong> Le clustering identifie 4 regimes :
            <strong>Sec</strong> (63% des mois — ete et periodes arides),
            <strong>Modere</strong> (25% — transitions),
            <strong>Humide</strong> (10% — hiver actif),
            <strong>Tres humide</strong> (2% — episodes exceptionnels).
            Cette segmentation guide la planification saisonniere de la gestion des reserves.
        </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════
#  PAGE : AIDE À LA DÉCISION
# ═════════════════════════════════════════════════════════════════════════
def page_decision(data):
    st.markdown('<div class="sec-title">Synthèse décisionnelle</div>', unsafe_allow_html=True)

    if 'pluie' not in data:
        return

    df = data['pluie']
    df_yearly = df.groupby('annee_hydrologique')['pluie_mm'].agg(
        pluie_totale='sum', pluie_max='max', jours_pluie=lambda x: (x > 0).sum()
    ).reset_index()
    mean_v = df_yearly['pluie_totale'].mean()
    last5 = df_yearly.tail(5)
    below = (last5['pluie_totale'] < mean_v).sum()
    trend = "baissière" if below >= 3 else "stable"

    # ── trend indicators ────────────────────────────────────────────────
    html = '<div class="kpi-row">'
    html += kpi("Tendance", trend.upper(), f"{below}/5 années sous la moyenne",
                "danger" if below >= 3 else "success")
    html += kpi("Pluie annuelle moy.", f"{mean_v:.0f} mm", "sur toute la période", "accent")
    if 'barrages' in data:
        taux = data['barrages'].sort_values('date').groupby('barrage')['taux_remplissage'].last().mean()
        html += kpi("Remplissage actuel", f"{taux:.0f}%", "moyenne des 5 barrages",
                    "success" if taux >= 70 else "warn")
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

    # ── combined chart ──────────────────────────────────────────────────
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df_yearly['annee_hydrologique'], y=df_yearly['pluie_totale'],
                         name="Pluie totale (mm)",
                         marker_color=[ACCENT if v >= mean_v else WARNING for v in df_yearly['pluie_totale']],
                         opacity=.7), secondary_y=False)
    fig.add_trace(go.Scatter(x=df_yearly['annee_hydrologique'], y=df_yearly['jours_pluie'],
                             name="Jours de pluie", mode='lines+markers',
                             line=dict(color=DANGER, width=2.5),
                             marker=dict(size=6)), secondary_y=True)
    fig.add_hline(y=mean_v, line_dash="dash", line_color=TEXT_MUT, line_width=1,
                  annotation_text=f"Moy. {mean_v:.0f} mm", secondary_y=False)
    fig.update_layout(title="Évolution pluviométrique : volume et fréquence",
                      height=420, **_BASE_LAYOUT)
    fig.update_yaxes(title_text="Pluie totale (mm)", secondary_y=False)
    fig.update_yaxes(title_text="Jours de pluie", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    # ── barrages status ─────────────────────────────────────────────────
    if 'barrages' in data:
        db = data['barrages']
        latest = db.sort_values('date').groupby('barrage').last().reset_index()
        fig = go.Figure()
        for _, r in latest.iterrows():
            t = r['taux_remplissage']
            c = SUCCESS if t >= 70 else (WARNING if t >= 50 else DANGER)
            fig.add_trace(go.Bar(x=[r['barrage']], y=[t], marker_color=c,
                                 text=f"{t:.1f}%", textposition='outside',
                                 showlegend=False))
        fig.add_hline(y=50, line_dash="dot", line_color=DANGER, annotation_text="Seuil critique")
        fig.add_hline(y=70, line_dash="dot", line_color=WARNING, annotation_text="Seuil d'attention")
        fig.update_layout(title="Taux de remplissage actuel", height=380,
                          **_BASE_LAYOUT)
        fig.update_yaxes(range=[0, 105], title_text="Taux (%)")
        st.plotly_chart(fig, use_container_width=True)

    # ── action cards ────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">Recommandations</div>', unsafe_allow_html=True)
    reco = st.columns(3)
    cards = [
        (DANGER, "Court terme", "Renforcer la surveillance des barrages sous 70% de remplissage. "
         "Activer les protocoles de gestion de crise si un barrage passe sous 50%."),
        (WARNING, "Moyen terme", "Exploiter le clustering pour anticiper les mois secs (profil 'Sec' = 63% des mois). "
         "Planifier les lachers d'eau et l'irrigation en consequence."),
        (SUCCESS, "Long terme", "La tendance pluviometrique sur 20+ ans permet d'adapter la strategie "
         "de gestion. Investir dans des infrastructures de stockage si la tendance baissiere se confirme."),
    ]
    for col, (color, title, body) in zip(reco, cards):
        with col:
            st.markdown(f"""
            <div class="reco-card" style="border-left:4px solid {color};">
                <div class="reco-title" style="color:{color};">{title}</div>
                <div class="reco-body">{body}</div>
            </div>""", unsafe_allow_html=True)

    # ── ML summary ──────────────────────────────────────────────────────
    if 'ml_results' in data:
        st.markdown('<div class="sec-title">Synthèse des modèles ML</div>', unsafe_allow_html=True)
        ml = data['ml_results']
        summary_data = {
            'Modèle': ['Random Forest Regressor', 'Random Forest Classifier', 'K-Means (k=4)'],
            'Tâche': ['Prédiction pluie (mm)', 'Jour pluvieux / sec', 'Profils mensuels'],
            'Métrique principale': [
                f"R² = {ml['regression']['R2']}",
                f"Accuracy = {ml['classification']['Accuracy']*100:.1f}%" if ml['classification']['Accuracy'] <= 1 else f"Accuracy = {ml['classification']['Accuracy']}",
                f"Silhouette = {ml['clustering']['silhouette']}"
            ],
            'Usage décisionnel': [
                'Estimation des apports futurs',
                'Alertes sécheresse',
                'Planification saisonnière'
            ]
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════
def main():
    data = load_data()

    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center; padding:1.2rem 0 .8rem;">
            <div style="font-size:1.5rem; font-weight:800; letter-spacing:-.02em;
                        color:#E0F2FE;">HydroInsight</div>
            <div style="font-size:.75rem; opacity:.7; margin-top:.2rem;">
                Pipeline Big Data</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("---")

        pages = {
            "Accueil":            page_accueil,
            "Exploration":        page_exploration,
            "Barrages":           page_barrages,
            "Streaming":          page_streaming,
            "Machine Learning":   page_ml,
            "Aide a la decision": page_decision,
        }

        choice = st.radio("Navigation", list(pages.keys()))

        st.markdown("---")
        st.markdown(f"""
        <div style="font-size:.75rem; opacity:.6; line-height:1.6;">
            <strong>Source</strong><br>data.gov.ma<br><br>
            <strong>Stack</strong><br>PySpark · Spark SQL<br>MLlib · Streamlit · Plotly<br><br>
            <strong>EMSI</strong> — 5IIR IA & Data
        </div>""", unsafe_allow_html=True)

    pages[choice](data)


if __name__ == '__main__':
    main()
