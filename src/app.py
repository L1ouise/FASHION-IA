import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from PIL import Image
from utile import init_tools, save_profile_to_qdrant, get_color_advice

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fashion AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;1,300;1,400&family=Jost:wght@300;400;500&display=swap');

:root {
  --cream:  #F8F4EF;
  --white:  #FFFFFF;
  --sand:   #E8DDD3;
  --taupe:  #C4A882;
  --walnut: #8B6E52;
  --ink:    #1E1A16;
  --muted:  #9A8E84;
  --sage:   #A8B5A2;
  --blush:  #E8C4B4;
  --glass:  rgba(255,255,255,0.7);
  --shadow: 0 4px 28px rgba(0,0,0,0.07);
  --radius: 20px;
}

html, body, [class*="css"] { font-family: 'Jost', sans-serif; }
.stApp { background: var(--cream); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 0 !important; }

/* ── Ambient light ── */
.stApp::before {
  content: '';
  position: fixed;
  width: 700px; height: 700px;
  top: -200px; right: -150px;
  background: radial-gradient(circle, rgba(196,168,130,0.18) 0%, transparent 65%);
  border-radius: 50%;
  pointer-events: none;
  z-index: 0;
}
.stApp::after {
  content: '';
  position: fixed;
  width: 500px; height: 500px;
  bottom: -100px; left: -100px;
  background: radial-gradient(circle, rgba(168,181,162,0.16) 0%, transparent 65%);
  border-radius: 50%;
  pointer-events: none;
  z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--white) !important;
  border-right: 1px solid var(--sand) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 2rem 1.4rem 1.5rem; }

/* ── Glass card ── */
.g-card {
  background: var(--glass);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  border: 1px solid rgba(255,255,255,0.88);
  border-radius: var(--radius);
  padding: 2rem;
  box-shadow: var(--shadow);
  margin-bottom: 1.2rem;
}

/* ── Eyebrow / labels ── */
.eyebrow {
  font-size: 0.56rem;
  letter-spacing: 0.4em;
  text-transform: uppercase;
  color: var(--taupe);
  margin-bottom: 0.35rem;
}
.section-label {
  font-size: 0.56rem;
  letter-spacing: 0.35em;
  text-transform: uppercase;
  color: var(--taupe);
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin-bottom: 1rem;
}
.section-label::after {
  content:'';
  flex:1;
  height:1px;
  background: linear-gradient(90deg, rgba(196,168,130,0.3), transparent);
}

/* ── Display titles ── */
.display-title {
  font-family: 'Cormorant Garamond', serif;
  font-size: clamp(2rem, 4vw, 3.2rem);
  font-weight: 300;
  color: var(--ink);
  line-height: 1;
  letter-spacing: -0.01em;
}
.display-title em { font-style: italic; color: var(--walnut); }
.display-sub {
  font-size: 0.78rem;
  color: var(--muted);
  font-weight: 300;
  line-height: 1.7;
  margin-top: 0.5rem;
}

/* ── Tags ── */
.tag-row { display:flex; flex-wrap:wrap; gap:0.4rem; margin:0.8rem 0; }
.tag {
  background: rgba(196,168,130,0.1);
  border: 1px solid rgba(196,168,130,0.28);
  border-radius: 999px;
  padding: 0.22rem 0.75rem;
  font-size: 0.56rem;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--walnut);
  font-weight: 500;
}

/* ── Inputs ── */
[data-testid="stTextInput"] input {
  background: var(--white) !important;
  border: 1px solid var(--sand) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font-family: 'Jost', sans-serif !important;
  font-size: 0.85rem !important;
  padding: 0.75rem 1.1rem !important;
}
[data-testid="stTextInput"] input:focus {
  border-color: var(--taupe) !important;
  box-shadow: 0 0 0 3px rgba(196,168,130,0.14) !important;
}
[data-testid="stTextInput"] label {
  color: var(--muted) !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.15em !important;
  text-transform: uppercase !important;
}

/* ── Select / Radio ── */
[data-testid="stSelectbox"] > div > div {
  background: var(--white) !important;
  border: 1px solid var(--sand) !important;
  border-radius: 12px !important;
  font-size: 0.82rem !important;
  color: var(--ink) !important;
}
[data-testid="stRadio"] label { font-size: 0.8rem !important; color: var(--ink) !important; }
[data-testid="stRadio"] > div { gap: 0.4rem !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
  background: rgba(255,255,255,0.55) !important;
  border: 1.5px dashed rgba(196,168,130,0.38) !important;
  border-radius: 14px !important;
  padding: 0.8rem !important;
}
[data-testid="stFileUploader"]:hover { border-color: var(--taupe) !important; }
[data-testid="stFileUploader"] label {
  color: var(--muted) !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
}

/* ── Buttons ── */
.stButton > button {
  background: var(--walnut) !important;
  color: #FFF !important;
  border: none !important;
  border-radius: 12px !important;
  font-family: 'Jost', sans-serif !important;
  font-size: 0.63rem !important;
  letter-spacing: 0.3em !important;
  text-transform: uppercase !important;
  font-weight: 500 !important;
  padding: 0.65rem 1.8rem !important;
  box-shadow: 0 4px 14px rgba(139,110,82,0.26) !important;
  width: 100% !important;
  transition: all 0.25s ease !important;
}
.stButton > button:hover {
  background: #7A5E42 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(139,110,82,0.36) !important;
}

/* ── Tabs (login) ── */
[data-testid="stTabs"] [role="tablist"] {
  border-bottom: 1px solid var(--sand) !important;
  gap: 0 !important;
}
[data-testid="stTabs"] button[role="tab"] {
  font-family: 'Jost', sans-serif !important;
  font-size: 0.65rem !important;
  letter-spacing: 0.25em !important;
  text-transform: uppercase !important;
  color: var(--muted) !important;
  font-weight: 500 !important;
  border: none !important;
  padding: 0.6rem 1.5rem !important;
  border-radius: 0 !important;
  background: transparent !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--walnut) !important;
  border-bottom: 1.5px solid var(--walnut) !important;
}

/* ── Images ── */
[data-testid="stImage"] img {
  border-radius: 14px !important;
  box-shadow: 0 6px 24px rgba(0,0,0,0.08) !important;
}

/* ── Result card ── */
.res-card {
  background: var(--white);
  border: 1px solid rgba(196,168,130,0.16);
  border-radius: 16px;
  overflow: hidden;
  box-shadow: 0 3px 16px rgba(0,0,0,0.05);
  transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.res-card:hover { transform: translateY(-3px); box-shadow: 0 10px 30px rgba(0,0,0,0.09); }
.res-card-body { padding: 0.8rem 1rem 0.9rem; }
.res-rank { font-size: 0.54rem; letter-spacing: 0.25em; text-transform: uppercase; color: var(--muted); }
.res-score { font-family: 'Cormorant Garamond', serif; font-size: 1.2rem; color: var(--ink); }
.score-track { background: rgba(196,168,130,0.12); border-radius:999px; height:3px; margin:0.35rem 0 0.25rem; overflow:hidden; }
.score-fill  { height:100%; border-radius:999px; background: linear-gradient(90deg,#D4B890,#8B6E52); }
.res-path    { font-size:0.6rem; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }

/* ── Divider ── */
.chic-divider {
  border:none; height:1px;
  background: linear-gradient(90deg, transparent, rgba(196,168,130,0.3) 40%, rgba(196,168,130,0.3) 60%, transparent);
  margin: 1.8rem 0;
}

/* ── Metric tile ── */
.metric-tile {
  background: rgba(196,168,130,0.07);
  border: 1px solid rgba(196,168,130,0.2);
  border-radius: 14px;
  padding: 1.1rem 1.2rem;
  text-align: center;
}
.metric-label { font-size:0.54rem; letter-spacing:0.3em; text-transform:uppercase; color:var(--muted); margin-bottom:0.25rem; }
.metric-value { font-family:'Cormorant Garamond',serif; font-size:1.9rem; color:var(--ink); font-weight:300; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width:4px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:rgba(196,168,130,0.3); border-radius:99px; }

/* ── Spinner ── */
[data-testid="stSpinner"] p { color:var(--walnut)!important; font-size:0.75rem!important; letter-spacing:0.1em!important; }

/* ── Success / Info ── */
[data-testid="stAlert"] {
  background: rgba(168,181,162,0.12) !important;
  border: 1px solid rgba(168,181,162,0.35) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font-size: 0.8rem !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
  background: rgba(255,255,255,0.6) !important;
  border: 1px solid var(--sand) !important;
  border-radius: 14px !important;
}
</style>
""", unsafe_allow_html=True)

# ─── SVG Illustrations ────────────────────────────────────────────────────────
def svg_mannequin():
    return """
    <svg width="160" height="220" viewBox="0 0 160 220" fill="none" xmlns="http://www.w3.org/2000/svg" style="opacity:0.55;">
      <!-- Head -->
      <ellipse cx="80" cy="28" rx="18" ry="22" fill="#E8DDD3" stroke="#C4A882" stroke-width="1.2"/>
      <!-- Neck -->
      <rect x="74" y="48" width="12" height="14" rx="4" fill="#E8DDD3" stroke="#C4A882" stroke-width="1"/>
      <!-- Shoulders -->
      <path d="M30 75 Q80 58 130 75" stroke="#C4A882" stroke-width="1.5" fill="none"/>
      <!-- Torso -->
      <path d="M40 75 L36 145 Q80 155 124 145 L120 75 Z" fill="#F0E8DE" stroke="#C4A882" stroke-width="1.2"/>
      <!-- Waist detail -->
      <path d="M42 110 Q80 118 118 110" stroke="#C4A882" stroke-width="0.8" stroke-dasharray="3 3" fill="none"/>
      <!-- Hips -->
      <path d="M36 145 Q30 165 34 185 Q80 195 126 185 Q130 165 124 145 Z" fill="#E8DDD3" stroke="#C4A882" stroke-width="1.2"/>
      <!-- Left arm -->
      <path d="M40 78 Q20 100 22 130 Q26 145 32 148" stroke="#C4A882" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <!-- Right arm -->
      <path d="M120 78 Q140 100 138 130 Q134 145 128 148" stroke="#C4A882" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <!-- Legs -->
      <path d="M56 185 Q52 200 52 215" stroke="#C4A882" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <path d="M104 185 Q108 200 108 215" stroke="#C4A882" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <!-- Star accent -->
      <text x="72" y="100" font-size="10" fill="#C4A882" opacity="0.6">✦</text>
    </svg>
    """

def svg_hanger():
    return """
    <svg width="140" height="120" viewBox="0 0 140 120" fill="none" xmlns="http://www.w3.org/2000/svg" style="opacity:0.5;">
      <!-- Hook -->
      <path d="M70 10 Q70 2 76 2 Q84 2 84 10 Q84 18 70 22" stroke="#C4A882" stroke-width="1.8" fill="none" stroke-linecap="round"/>
      <!-- Bar -->
      <line x1="70" y1="22" x2="70" y2="38" stroke="#C4A882" stroke-width="1.5"/>
      <!-- Hanger arms -->
      <path d="M70 38 Q30 50 12 72 Q8 78 16 82 L70 82 L124 82 Q132 78 128 72 Q110 50 70 38Z" fill="#F0E8DE" stroke="#C4A882" stroke-width="1.3"/>
      <!-- Garment hint -->
      <path d="M20 82 Q18 95 22 108 Q70 115 118 108 Q122 95 120 82Z" fill="#E8DDD3" stroke="#C4A882" stroke-width="1"/>
      <!-- Stitch details -->
      <path d="M40 90 Q70 94 100 90" stroke="#C4A882" stroke-width="0.7" stroke-dasharray="2 3" fill="none"/>
      <path d="M35 100 Q70 105 105 100" stroke="#C4A882" stroke-width="0.7" stroke-dasharray="2 3" fill="none"/>
    </svg>
    """

def svg_chart_deco():
    return """
    <svg width="180" height="100" viewBox="0 0 180 100" fill="none" xmlns="http://www.w3.org/2000/svg" style="opacity:0.4;">
      <!-- Grid lines -->
      <line x1="10" y1="80" x2="170" y2="80" stroke="#C4A882" stroke-width="0.7"/>
      <line x1="10" y1="55" x2="170" y2="55" stroke="#C4A882" stroke-width="0.4" stroke-dasharray="3 3"/>
      <line x1="10" y1="30" x2="170" y2="30" stroke="#C4A882" stroke-width="0.4" stroke-dasharray="3 3"/>
      <!-- Bars -->
      <rect x="20"  y="50" width="18" height="30" rx="4" fill="#C4A882" opacity="0.5"/>
      <rect x="48"  y="35" width="18" height="45" rx="4" fill="#C4A882" opacity="0.7"/>
      <rect x="76"  y="45" width="18" height="35" rx="4" fill="#C4A882" opacity="0.55"/>
      <rect x="104" y="25" width="18" height="55" rx="4" fill="#8B6E52" opacity="0.65"/>
      <rect x="132" y="40" width="18" height="40" rx="4" fill="#C4A882" opacity="0.6"/>
      <!-- Sparkle -->
      <text x="108" y="20" font-size="9" fill="#C4A882">✦</text>
    </svg>
    """

def svg_lock():
    return """
    <svg width="90" height="110" viewBox="0 0 90 110" fill="none" xmlns="http://www.w3.org/2000/svg" style="opacity:0.55;">
      <!-- Shackle -->
      <path d="M22 44 Q22 14 45 14 Q68 14 68 44" stroke="#C4A882" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      <!-- Body -->
      <rect x="12" y="44" width="66" height="52" rx="12" fill="#F0E8DE" stroke="#C4A882" stroke-width="1.5"/>
      <!-- Keyhole -->
      <circle cx="45" cy="66" r="8" fill="#C4A882" opacity="0.5"/>
      <rect x="41" y="70" width="8" height="14" rx="3" fill="#C4A882" opacity="0.5"/>
      <!-- Star -->
      <text x="38" y="56" font-size="8" fill="#C4A882" opacity="0.4">✦</text>
    </svg>
    """

# ─── Session state ────────────────────────────────────────────────────────────
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username  = ""
    st.session_state.teint     = "Intermédiaire / Mat"
    st.session_state.morpho    = "X"

# ─────────────────────────────────────────────────────────────────────────────
#  LOGIN SCREEN
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.logged_in:

    # Centered layout
    _, center, _ = st.columns([1, 1.2, 1])
    with center:
        st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)

        # Illustration + branding
        st.markdown(f"""
        <div style="text-align:center;margin-bottom:1.5rem;">
          {svg_lock()}
          <div class="eyebrow" style="text-align:center;justify-content:center;display:flex;margin-bottom:0.3rem;">Collection · 2026</div>
          <div class="display-title" style="text-align:center;">Fashion <em>AI</em></div>
          <div class="display-sub" style="text-align:center;font-size:0.72rem;margin-top:0.4rem;">
            Votre assistant style personnel
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="g-card">', unsafe_allow_html=True)

        tab1, tab2 = st.tabs(["Connexion", "Inscription"])

        with tab1:
            st.markdown('<div style="margin-top:0.5rem"></div>', unsafe_allow_html=True)
            user = st.text_input("Nom d'utilisateur", placeholder="Votre pseudo…", key="login_user")
            st.markdown('<div style="margin-top:0.8rem"></div>', unsafe_allow_html=True)
            if st.button("Se connecter →", key="btn_login"):
                if user.strip():
                    st.session_state.logged_in = True
                    st.session_state.username  = user.strip()
                    st.rerun()

        with tab2:
            st.markdown('<div style="margin-top:0.5rem"></div>', unsafe_allow_html=True)
            new_user = st.text_input("Choisissez un pseudo", placeholder="Votre identité…", key="reg_user")
            st.markdown('<div style="margin-top:0.8rem"></div>', unsafe_allow_html=True)
            if st.button("Créer mon compte →", key="btn_register"):
                if new_user.strip():
                    st.session_state.logged_in = True
                    st.session_state.username  = new_user.strip()
                    st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align:center;margin-top:1.2rem;">
          <div class="tag-row" style="justify-content:center;">
            <span class="tag">CLIP ViT-B/32</span>
            <span class="tag">Qdrant</span>
            <span class="tag">Personnalisé</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
else:
    model, client = init_tools()

    # ── Sidebar ─────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="margin-bottom:1.5rem;padding-bottom:1.5rem;border-bottom:1px solid #E8DDD3;">
          <div class="eyebrow">Connecté en tant que</div>
          <div class="display-title" style="font-size:1.6rem;">
            {st.session_state.username}
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Déconnexion", key="logout"):
            st.session_state.logged_in = False
            st.rerun()

        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

        # Profile expander
        with st.expander("✦ Modifier mon profil"):
            with st.form("profile_form"):
                st.markdown('<div class="eyebrow" style="margin-bottom:0.5rem;">Teint</div>', unsafe_allow_html=True)
                teint = st.radio(
                    label="",
                    options=["Clair / Pâle", "Intermédiaire / Mat", "Foncé / Noir"],
                    index=["Clair / Pâle", "Intermédiaire / Mat", "Foncé / Noir"].index(st.session_state.teint),
                    label_visibility="collapsed",
                )
                st.markdown('<div class="eyebrow" style="margin-top:0.8rem;margin-bottom:0.4rem;">Morphologie</div>', unsafe_allow_html=True)
                morpho = st.selectbox(
                    label="",
                    options=["A", "V", "H", "X", "O"],
                    index=["A", "V", "H", "X", "O"].index(st.session_state.morpho),
                    label_visibility="collapsed",
                )
                if st.form_submit_button("Mettre à jour →"):
                    st.session_state.teint  = teint
                    st.session_state.morpho = morpho
                    save_profile_to_qdrant(client, model, st.session_state.username, {"teint": teint, "morpho": morpho})
                    st.success("Profil mis à jour ✦")

        st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">Navigation</div>', unsafe_allow_html=True)
        mode = st.selectbox(
            label="",
            options=["Recherche", "Look Generator", "Analytics"],
            label_visibility="collapsed",
        )

        # Bottom stack info
        st.markdown("""
        <div style="margin-top:2.5rem;padding-top:1.2rem;border-top:1px solid #E8DDD3;">
          <div class="eyebrow" style="margin-bottom:0.7rem;">Stack</div>
        """, unsafe_allow_html=True)
        for t in ["CLIP ViT-B/32", "Qdrant", "Sentence-Transformers"]:
            st.markdown(f'<div style="font-size:0.68rem;color:#9A8E84;padding:0.2rem 0;font-weight:300;">· {t}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── RECHERCHE ────────────────────────────────────────────────────────────
    if mode == "Recherche":
        col_head, col_illu = st.columns([2, 1])
        with col_head:
            st.markdown("""
            <div style="padding:2.5rem 0 0 2.5rem;">
              <div class="eyebrow">✦ Mode 01</div>
              <div class="display-title">Recherche <em>Intelligente</em></div>
              <div class="display-sub">Décrivez un vêtement en mots — notre modèle CLIP retrouve les pièces les plus proches.</div>
            </div>
            """, unsafe_allow_html=True)
        with col_illu:
            st.markdown(f'<div style="display:flex;justify-content:flex-end;padding:1.5rem 2rem 0 0;">{svg_hanger()}</div>', unsafe_allow_html=True)

        st.markdown('<div style="padding:0 2.5rem 3rem;">', unsafe_allow_html=True)
        st.markdown('<div class="g-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Requête textuelle</div>', unsafe_allow_html=True)
        q = st.text_input(
            label="",
            placeholder="ex : Robe d'été fleurie, Veste cuir oversize…",
            label_visibility="collapsed",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        if q:
            st.markdown('<hr class="chic-divider">', unsafe_allow_html=True)
            with st.spinner("Encodage · Recherche…"):
                vec = model.encode(q).tolist()
                res = client.search(collection_name="fashion_items", query_vector=vec, limit=4)

            st.markdown(f'<div class="section-label">Résultats · {len(res)} correspondances</div>', unsafe_allow_html=True)
            cols = st.columns(len(res), gap="medium")
            for i, (col, h) in enumerate(zip(cols, res)):
                score_pct = round(h.score * 100)
                fname = h.payload.get("path", "").split("/")[-1]
                with col:
                    st.markdown('<div class="res-card">', unsafe_allow_html=True)
                    st.image(h.payload["path"], use_container_width=True)
                    st.markdown(f"""
                    <div class="res-card-body">
                      <div style="display:flex;justify-content:space-between;align-items:baseline;">
                        <span class="res-rank">Rang {i+1}</span>
                        <span class="res-score">{score_pct}%</span>
                      </div>
                      <div class="score-track"><div class="score-fill" style="width:{score_pct}%"></div></div>
                      <div class="res-path">{fname}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── LOOK GENERATOR ───────────────────────────────────────────────────────
    elif mode == "Look Generator":
        col_head, col_illu = st.columns([2, 1])
        with col_head:
            st.markdown("""
            <div style="padding:2.5rem 0 0 2.5rem;">
              <div class="eyebrow">✦ Mode 02</div>
              <div class="display-title">Salon <em>d'Essayage</em></div>
              <div class="display-sub">Uploadez une pièce — l'IA compose les suggestions complémentaires selon votre profil.</div>
            </div>
            """, unsafe_allow_html=True)
        with col_illu:
            st.markdown(f'<div style="display:flex;justify-content:flex-end;padding:1.5rem 1rem 0 0;">{svg_mannequin()}</div>', unsafe_allow_html=True)

        st.markdown('<div style="padding:0 2.5rem 3rem;">', unsafe_allow_html=True)

        # Color advice banner
        advice = get_color_advice(st.session_state.teint)
        st.markdown(f"""
        <div style="background:rgba(168,181,162,0.12);border:1px solid rgba(168,181,162,0.3);
                    border-radius:14px;padding:1rem 1.3rem;margin-bottom:1.2rem;
                    display:flex;align-items:center;gap:0.8rem;">
          <span style="font-size:1rem;">🎨</span>
          <div>
            <div class="eyebrow" style="margin-bottom:0.1rem;">Conseil couleur · {st.session_state.teint}</div>
            <div style="font-size:0.78rem;color:#4A403A;font-weight:300;">{advice}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_up, col_res = st.columns([1, 2.2], gap="large")

        with col_up:
            st.markdown('<div class="g-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Pièce de base</div>', unsafe_allow_html=True)
            img = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if img:
                st.image(Image.open(img), use_container_width=True)
                st.markdown("""
                <div class="tag-row" style="margin-top:0.7rem;">
                  <span class="tag">Votre sélection</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="text-align:center;padding:1.5rem 0;">
                  {svg_hanger()}
                  <div style="font-size:0.68rem;color:#9A8E84;margin-top:0.5rem;font-weight:300;">
                    Glissez une pièce ici
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_res:
            if img:
                with st.spinner("Composition du look…"):
                    vec = model.encode(Image.open(img)).tolist()
                    res = client.search(collection_name="fashion_items", query_vector=vec, limit=5)

                st.markdown('<div class="section-label">Suggestions assorties</div>', unsafe_allow_html=True)
                s_cols = st.columns(4, gap="small")
                for i, (col, h) in enumerate(zip(s_cols, res[1:])):
                    score_pct = round(h.score * 100)
                    fname = h.payload.get("path", "").split("/")[-1]
                    with col:
                        st.markdown('<div class="res-card">', unsafe_allow_html=True)
                        st.image(h.payload["path"], use_container_width=True)
                        st.markdown(f"""
                        <div class="res-card-body">
                          <div style="display:flex;justify-content:space-between;align-items:baseline;">
                            <span class="res-rank">#{i+1}</span>
                            <span class="res-score">{score_pct}%</span>
                          </div>
                          <div class="score-track"><div class="score-fill" style="width:{score_pct}%"></div></div>
                          <div class="res-path">{fname}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="g-card" style="text-align:center;padding:3.5rem 2rem;">
                  {svg_mannequin()}
                  <div style="font-family:'Cormorant Garamond',serif;font-size:1.15rem;color:#9A8E84;font-weight:300;margin-top:0.5rem;">
                    Uploadez une pièce pour<br>découvrir les suggestions
                  </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ── ANALYTICS ────────────────────────────────────────────────────────────
    elif mode == "Analytics":
        col_head, col_illu = st.columns([2, 1])
        with col_head:
            st.markdown("""
            <div style="padding:2.5rem 0 0 2.5rem;">
              <div class="eyebrow">✦ Mode 03</div>
              <div class="display-title">Style <em>Analytics</em></div>
              <div class="display-sub">Visualisation PCA de l'espace vectoriel — explorez la distribution des styles de votre catalogue.</div>
            </div>
            """, unsafe_allow_html=True)
        with col_illu:
            st.markdown(f'<div style="display:flex;justify-content:flex-end;align-items:flex-end;padding:1.5rem 1.5rem 0 0;">{svg_chart_deco()}</div>', unsafe_allow_html=True)

        st.markdown('<div style="padding:0 2.5rem 3rem;">', unsafe_allow_html=True)

        with st.spinner("Chargement des vecteurs · Réduction PCA…"):
            pts  = client.scroll(collection_name="fashion_items", with_vectors=True, limit=100)[0]
            vecs = [p.vector for p in pts]
            pca  = PCA(n_components=2)
            comp = pca.fit_transform(vecs)
            df   = pd.DataFrame(comp, columns=["x", "y"])
            df["Nom"] = [p.payload.get("filename", f"Item {i}") for i, p in enumerate(pts)]

        # Styled Plotly
        fig = px.scatter(df, x="x", y="y", hover_name="Nom", color_discrete_sequence=["#C4A882"])
        fig.update_traces(
            marker=dict(size=9, opacity=0.72, line=dict(width=1, color="#8B6E52")),
            hovertemplate="<b>%{hovertext}</b><extra></extra>",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.55)",
            font=dict(family="Jost, sans-serif", color="#1E1A16", size=11),
            title=dict(
                text="Carte des Styles · Espace Vectoriel CLIP",
                font=dict(family="Cormorant Garamond, serif", size=22, color="#1E1A16"),
                x=0.03, y=0.97,
            ),
            xaxis=dict(showgrid=True, gridcolor="rgba(196,168,130,0.15)", zeroline=False, showline=False, tickfont=dict(size=10, color="#9A8E84"), title=""),
            yaxis=dict(showgrid=True, gridcolor="rgba(196,168,130,0.15)", zeroline=False, showline=False, tickfont=dict(size=10, color="#9A8E84"), title=""),
            hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#C4A882", font=dict(family="Jost, sans-serif", size=12, color="#1E1A16")),
            margin=dict(l=30, r=30, t=60, b=30),
        )

        st.markdown('<div class="g-card" style="padding:1.5rem;">', unsafe_allow_html=True)
        st.markdown("""
        <div class="tag-row">
          <span class="tag">PCA 2D</span>
          <span class="tag">CLIP ViT-B/32</span>
          <span class="tag">Similarité cosinus</span>
        </div>
        """, unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        variance = pca.explained_variance_ratio_
        m1, m2, m3 = st.columns(3, gap="medium")
        for col, label, val in [
            (m1, "Variance axe 1", f"{variance[0]*100:.1f}%"),
            (m2, "Variance axe 2", f"{variance[1]*100:.1f}%"),
            (m3, "Articles analysés", str(len(pts))),
        ]:
            with col:
                st.markdown(f"""
                <div class="metric-tile">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value">{val}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)