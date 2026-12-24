"""
app - Copy.py — Streamlit UI for Healthcare FAQ Assistant (MedQA v3.0)
Premium, Production-Quality Clinical Interface
Features:
  - Deep Botanical Graphite (Dark) & Warm Ivory / Muted Sage (Light) Theming
  - Real dark/light theme switcher with session state persistence
  - Distraction-free clinical conversation with full Markdown & safe HTML escaping
  - Multi-state domain handling (reliable, insufficient context, out of domain)
  - Traceable NIH MedQuAD source evidence panel with question-type badges
  - RAGAS evaluation dashboard with A/B comparative metrics, CSV viewer, and export
  - Zero loss of existing RAG, chat, source, or evaluation functionality
"""

import streamlit as st
import json
import os
import sys
import html
import markdown
import pandas as pd
from datetime import datetime

# ─────────────────────────────────────────────
# PATH & ENVIRONMENT NORMALIZATION
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

# ─────────────────────────────────────────────
# PAGE CONFIG — must be first Streamlit command
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="MedQA v3.0 : Healthcare FAQ Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────
if "chain"        not in st.session_state: st.session_state.chain        = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []
# Per-session LLM memory (list of Human/AIMessage). This MUST live in
# session_state and not on the chain: @st.cache_resource hands the SAME chain
# object to every browser session, so a buffer held on the chain leaks one
# user's conversation into another user's prompt context.
if "llm_history"  not in st.session_state: st.session_state.llm_history  = []
if "last_sources" not in st.session_state: st.session_state.last_sources = []
if "chain_loaded" not in st.session_state: st.session_state.chain_loaded = False
if "active_tab"   not in st.session_state: st.session_state.active_tab   = "chat"
if "theme"        not in st.session_state: st.session_state.theme        = "light"

# ─────────────────────────────────────────────
# LAZY LOAD CHAIN
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_chain():
    from chain import HealthcareQAChain
    return HealthcareQAChain()

# ─────────────────────────────────────────────
# THEME SYSTEM & CSS STYLING
# ─────────────────────────────────────────────
def get_theme_css(theme: str) -> str:
    """
    Returns scoped CSS tailored to the selected theme.
    Dark: Deep botanical graphite with sage accents.
    Light: Warm ivory with muted forest/sage accents.
    """
    if theme == "light":
        # Warm ivory & muted sage
        css_vars = """
        --bg-app: #F5F6F1;
        --bg-sidebar: #ECEFEA;
        --surface-primary: #FFFFFF;
        --surface-raised: #EAEFE7;
        --surface-subtle: #F0F4EE;
        --border-subtle: #DDE3DB;
        --border-medium: #C8D1C6;
        --border-focus: #326A55;
        --text-primary: #222B25;
        --text-secondary: #58655D;
        --text-muted: #7A877F;
        --accent-primary: #326A55;
        --accent-hover: #265442;
        --accent-subtle-bg: #E5EFE8;
        --accent-subtle-border: #BCD5C5;
        --user-bubble-bg: #E9EFEA;
        --user-bubble-border: #D2DED5;
        --user-bubble-text: #222B25;
        --assistant-bubble-bg: #FFFFFF;
        --assistant-bubble-border: #DDE3DB;
        --assistant-bubble-text: #222B25;
        --status-ready-text: #205E3C;
        --status-ready-bg: #E6F4EB;
        --status-ready-border: #BCE2C9;
        --status-warn-text: #8E5C00;
        --status-warn-bg: #FCF5E8;
        --status-warn-border: #E8D3A5;
        --status-ood-text: #4E5952;
        --status-ood-bg: #EFF3EF;
        --status-ood-border: #D0D7D1;
        --card-shadow: 0 1px 3px rgba(0,0,0,0.05), 0 4px 12px rgba(34,43,37,0.03);
        --input-bg: #FFFFFF;
        --input-border: #DDE3DB;
        --pill-qtype-bg: #E3EDE6;
        --pill-qtype-text: #2B5742;
        --pill-qtype-border: #C8DDD0;
        --code-bg: #EBEFE9;
        """
    else:
        # Deep botanical graphite
        css_vars = """
        --bg-app: #111815;
        --bg-sidebar: #141C18;
        --surface-primary: #19211D;
        --surface-raised: #202B25;
        --surface-subtle: #161F1A;
        --border-subtle: #2D3A33;
        --border-medium: #3A4B42;
        --border-focus: #8EB5A0;
        --text-primary: #E7EDE8;
        --text-secondary: #A1AEA5;
        --text-muted: #849188;
        --accent-primary: #8EB5A0;
        --accent-hover: #78A58D;
        --accent-subtle-bg: #24372D;
        --accent-subtle-border: #354F41;
        --user-bubble-bg: #212F28;
        --user-bubble-border: #32473D;
        --user-bubble-text: #E7EDE8;
        --assistant-bubble-bg: #19211D;
        --assistant-bubble-border: #2D3A33;
        --assistant-bubble-text: #E7EDE8;
        --status-ready-text: #78C496;
        --status-ready-bg: #1B2E23;
        --status-ready-border: #294D37;
        --status-warn-text: #E5B362;
        --status-warn-bg: #2C2214;
        --status-warn-border: #5A4322;
        --status-ood-text: #A4B2AA;
        --status-ood-bg: #1D2621;
        --status-ood-border: #36433C;
        --card-shadow: 0 4px 20px rgba(0,0,0,0.22);
        --input-bg: #19211D;
        --input-border: #2D3A33;
        --pill-qtype-bg: #24372D;
        --pill-qtype-text: #A7CEB7;
        --pill-qtype-border: #354F41;
        --code-bg: #121915;
        """

    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {{
        {css_vars}
        --font-serif: 'Newsreader', Georgia, serif;
        --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        --font-mono: 'JetBrains Mono', Consolas, monospace;
    }}

    /* Global Streamlit Container Overrides */
    html, body, [data-testid="stApp"], .stApp,
    [data-testid="stAppViewContainer"], .main,
    [data-testid="stMainBlockContainer"],
    section.main > div {{
        background-color: var(--bg-app) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-sans) !important;
    }}

    /* Header bar visibility & background */
    header[data-testid="stHeader"] {{
        background-color: var(--bg-app) !important;
        border-bottom: 1px solid var(--border-subtle) !important;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div {{
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }}
    [data-testid="stSidebar"] * {{
        color: var(--text-secondary);
        font-family: var(--font-sans);
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] b {{
        color: var(--text-primary) !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: var(--border-subtle) !important;
        margin: 16px 0 !important;
    }}

    /* Typography Hierarchy */
    h1, h2, h3, h4, h5, h6 {{
        color: var(--text-primary) !important;
        font-family: var(--font-serif) !important;
        letter-spacing: -0.015em !important;
        font-weight: 500 !important;
    }}
    p, span, label, li {{
        color: var(--text-primary);
        font-family: var(--font-sans);
    }}

    /* Streamlit Native Buttons */
    .stButton button {{
        background-color: var(--surface-primary) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 9px !important;
        font-family: var(--font-sans) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 8px 16px !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        box-shadow: var(--card-shadow) !important;
    }}
    .stButton button:not([kind="primary"]):hover {{
        background-color: var(--accent-subtle-bg) !important;
        border-color: var(--accent-subtle-border) !important;
        transform: translateY(-1px);
    }}
    .stButton button:not([kind="primary"]):hover,
    .stButton button:not([kind="primary"]):hover * {{
        color: var(--text-primary) !important;
    }}
    .stButton button:active {{
        transform: translateY(0);
    }}

    /* Primary Accent Buttons (Active Nav or Primary Action) */
    .stButton button[kind="primary"] {{
        background-color: var(--accent-primary) !important;
        color: {"#FFFFFF" if theme == "light" else "#111815"} !important;
        border: 1px solid var(--accent-primary) !important;
        font-weight: 600 !important;
    }}
    .stButton button[kind="primary"]:hover {{
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        color: {"#FFFFFF" if theme == "light" else "#111815"} !important;
    }}
    .stButton button[kind="primary"] * {{
        color: {"#FFFFFF" if theme == "light" else "#111815"} !important;
    }}

    /* Secondary button label text must follow the APP theme.
       Streamlit's own base theme (config.toml base="dark") otherwise leaks a
       light label color onto the inner <p>/<span>, which is invisible on the
       light-mode suggestion buttons. Force it to the themed text color. */
    .stButton button:not([kind="primary"]),
    .stButton button:not([kind="primary"]) p,
    .stButton button:not([kind="primary"]) span,
    .stButton button:not([kind="primary"]) div {{
        color: var(--text-primary) !important;
    }}

    /* Form submit button ("Ask →") uses a different wrapper than .stButton,
       so style it explicitly to the sage accent (not Streamlit's default red). */
    [data-testid="stFormSubmitButton"] > button {{
        background-color: var(--accent-primary) !important;
        border: 1px solid var(--accent-primary) !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        box-shadow: var(--card-shadow) !important;
    }}
    [data-testid="stFormSubmitButton"] > button:hover {{
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }}
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stFormSubmitButton"] > button p,
    [data-testid="stFormSubmitButton"] > button span,
    [data-testid="stFormSubmitButton"] > button div {{
        color: {"#FFFFFF" if theme == "light" else "#111815"} !important;
    }}

    /* Form & Input Fields */
    .stTextInput > div > div > input {{
        background-color: var(--input-bg) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--input-border) !important;
        border-radius: 10px !important;
        font-family: var(--font-sans) !important;
        font-size: 0.94rem !important;
        padding: 12px 16px !important;
        transition: all 0.2s ease !important;
    }}
    .stTextInput > div > div > input:focus {{
        border-color: var(--border-focus) !important;
        box-shadow: 0 0 0 3px var(--accent-subtle-bg) !important;
    }}
    .stTextInput > div > div > input::placeholder {{
        color: var(--text-muted) !important;
        opacity: 0.85;
    }}

    /* Radio Appearance Selector */
    div[data-testid="stRadio"] > div {{
        background: var(--surface-subtle);
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--border-subtle);
        gap: 4px;
    }}
    div[data-testid="stRadio"] label {{
        padding: 4px 12px;
        border-radius: 7px;
        cursor: pointer;
        font-size: 0.82rem;
        font-weight: 500;
        transition: background 0.15s;
    }}

    /* Selectbox & Popovers */
    .stSelectbox label, .stTextInput label {{
        color: var(--text-secondary) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em !important;
        margin-bottom: 4px !important;
    }}
    .stSelectbox > div > div,
    .stSelectbox [data-baseweb="select"] {{
        background-color: var(--surface-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 9px !important;
    }}
    .stSelectbox [data-baseweb="select"] * {{
        color: var(--text-primary) !important;
    }}
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {{
        background-color: var(--surface-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 9px !important;
        box-shadow: var(--card-shadow) !important;
    }}
    li[role="option"] {{
        color: var(--text-primary) !important;
        font-family: var(--font-sans) !important;
    }}
    li[role="option"]:hover, li[aria-selected="true"] {{
        background-color: var(--surface-raised) !important;
        color: var(--accent-primary) !important;
    }}

    /* Help tooltips (the "?" / button help popups) — theme them so they are not
       a black box in light mode. */
    [data-testid="stTooltipContent"],
    div[data-baseweb="tooltip"],
    div[data-baseweb="tooltip"] > div {{
        background-color: var(--surface-raised) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 8px !important;
        box-shadow: var(--card-shadow) !important;
    }}
    [data-testid="stTooltipContent"] *,
    div[data-baseweb="tooltip"] * {{
        color: var(--text-primary) !important;
    }}

    /* Dataframe Styling */
    [data-testid="stDataFrame"], .stDataFrame {{
        background-color: var(--surface-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        box-shadow: var(--card-shadow);
    }}

    /* Expanders */
    .stExpander {{
        background-color: var(--surface-primary) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
    }}
    .stExpander summary {{
        color: var(--text-primary) !important;
        font-weight: 500 !important;
    }}
    /* Expander hover: tinted highlight instead of Streamlit's near-black default */
    .stExpander:hover {{
        border-color: var(--accent-subtle-border) !important;
    }}
    .stExpander summary:hover {{
        background-color: var(--accent-subtle-bg) !important;
    }}
    .stExpander summary:hover,
    .stExpander summary:hover * {{
        color: var(--text-primary) !important;
    }}

    /* Form container */
    [data-testid="stForm"] {{
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
    }}

    /* Layout Spacing */
    .block-container {{
        max-width: 1320px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3.5rem !important;
    }}

    /* App Header — flat, chatbot-style (name on top line, one feature pill) */
    .app-header {{
        padding: 4px 2px 18px 2px;
        margin-bottom: 22px;
        border-bottom: 1px solid var(--border-subtle);
    }}
    .app-header h1 {{
        font-family: var(--font-serif) !important;
        font-size: 2.15rem;
        font-weight: 600;
        color: var(--text-primary) !important;
        margin: 0;
        line-height: 1.12;
        letter-spacing: -0.02em;
    }}
    .app-header .app-subtitle {{
        font-size: 0.9rem;
        color: var(--text-secondary);
        margin: 9px 0 14px 0;
        font-weight: 400;
    }}
    .app-feature-pill {{
        display: inline-block;
        font-family: var(--font-mono);
        font-size: 0.73rem;
        letter-spacing: 0.02em;
        color: var(--text-muted);
        background-color: var(--surface-subtle);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 5px 14px;
    }}

    /* Sidebar navigation — render native buttons as a clean nav list */
    [data-testid="stSidebar"] .stButton button {{
        justify-content: flex-start !important;
        text-align: left !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        box-shadow: none !important;
        font-weight: 500 !important;
    }}
    [data-testid="stSidebar"] .stButton button:hover {{
        background-color: var(--accent-subtle-bg) !important;
        border-color: var(--accent-subtle-border) !important;
        transform: none !important;
    }}
    [data-testid="stSidebar"] .stButton button[kind="primary"] {{
        background-color: var(--accent-subtle-bg) !important;
        border: 1px solid var(--accent-subtle-border) !important;
        border-left: 3px solid var(--accent-primary) !important;
        border-radius: 8px !important;
    }}
    [data-testid="stSidebar"] .stButton button[kind="primary"]:hover {{
        background-color: var(--accent-subtle-bg) !important;
        border-color: var(--accent-primary) !important;
    }}
    [data-testid="stSidebar"] .stButton button[kind="primary"],
    [data-testid="stSidebar"] .stButton button[kind="primary"] * {{
        color: var(--accent-primary) !important;
    }}

    /* Chat Messages Layout */
    .chat-flow {{
        display: flex;
        flex-direction: column;
        gap: 16px;
        margin-bottom: 20px;
    }}
    .chat-message-row {{
        display: flex;
        flex-direction: column;
        width: 100%;
        margin-bottom: 12px;
    }}
    .user-row {{
        align-items: flex-end;
    }}
    .assistant-row {{
        align-items: flex-start;
    }}

    .chat-bubble {{
        max-width: 90%;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: var(--card-shadow);
        position: relative;
    }}
    .user-bubble {{
        background-color: var(--user-bubble-bg);
        border: 1px solid var(--user-bubble-border);
        color: var(--user-bubble-text);
        border-bottom-right-radius: 4px;
    }}
    .assistant-bubble {{
        background-color: var(--assistant-bubble-bg);
        border: 1px solid var(--assistant-bubble-border);
        color: var(--assistant-bubble-text);
        border-bottom-left-radius: 4px;
        width: 100%;
        max-width: 100%;
    }}

    .bubble-role-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
        padding-bottom: 6px;
        border-bottom: 1px solid var(--border-subtle);
    }}
    .bubble-role-name {{
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        display: flex;
        align-items: center;
        gap: 6px;
    }}
    .grounded-badge {{
        background-color: var(--status-ready-bg);
        border: 1px solid var(--status-ready-border);
        color: var(--status-ready-text);
        font-size: 0.69rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 12px;
        letter-spacing: 0.03em;
    }}
    .bubble-body {{
        font-size: 0.94rem;
        line-height: 1.68;
        color: var(--text-primary);
    }}
    .bubble-body p {{
        margin-bottom: 0.8em;
    }}
    .bubble-body p:last-child {{
        margin-bottom: 0;
    }}
    .bubble-body ul, .bubble-body ol {{
        margin: 0.5em 0 0.8em 1.4em;
        padding: 0;
    }}
    .bubble-body li {{
        margin-bottom: 0.4em;
        line-height: 1.6;
    }}
    .bubble-body strong, .bubble-body b {{
        color: var(--text-primary);
        font-weight: 600;
    }}

    /* Fallback State Cards */
    .insufficient-bubble {{
        background-color: var(--status-warn-bg);
        border: 1px solid var(--status-warn-border);
        border-left: 4px solid var(--status-warn-text);
        color: var(--text-primary);
        border-radius: 10px;
        padding: 16px 18px;
        width: 100%;
    }}
    .insufficient-title {{
        color: var(--status-warn-text);
        font-weight: 600;
        font-size: 0.88rem;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }}
    .out-of-domain-bubble {{
        background-color: var(--status-ood-bg);
        border: 1px solid var(--status-ood-border);
        border-left: 4px solid var(--status-ood-text);
        color: var(--text-primary);
        border-radius: 10px;
        padding: 16px 18px;
        width: 100%;
    }}
    .out-of-domain-title {{
        color: var(--status-ood-text);
        font-weight: 600;
        font-size: 0.88rem;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }}

    /* Empty State Welcome Card */
    .empty-welcome-card {{
        background-color: var(--surface-primary);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 28px 24px;
        text-align: center;
        margin-bottom: 24px;
        box-shadow: var(--card-shadow);
    }}
    .empty-welcome-card h3 {{
        font-family: var(--font-serif) !important;
        font-size: 1.35rem;
        margin: 0 0 8px 0;
        color: var(--text-primary) !important;
    }}
    .empty-welcome-card p {{
        font-size: 0.88rem;
        color: var(--text-secondary);
        max-width: 580px;
        margin: 0 auto 18px auto;
        line-height: 1.6;
    }}

    /* Section Subheadings */
    .section-lead {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--border-subtle);
    }}
    .section-lead h2, .section-lead h3 {{
        font-family: var(--font-serif) !important;
        font-size: 1.25rem;
        margin: 0;
        color: var(--text-primary) !important;
    }}
    .section-lead-badge {{
        font-size: 0.72rem;
        font-weight: 500;
        color: var(--text-muted);
        background: var(--surface-raised);
        padding: 2px 8px;
        border-radius: 10px;
        border: 1px solid var(--border-subtle);
    }}

    /* Source Cards (Evidence Panel) */
    .source-item {{
        background-color: var(--surface-primary);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        transition: border-color 0.15s ease;
        box-shadow: var(--card-shadow);
    }}
    .source-item:hover {{
        border-color: var(--border-medium);
    }}
    .source-header-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 6px;
    }}
    .source-pill {{
        background-color: var(--pill-qtype-bg);
        color: var(--pill-qtype-text);
        border: 1px solid var(--pill-qtype-border);
        border-radius: 14px;
        padding: 2px 8px;
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}
    .source-num {{
        font-size: 0.72rem;
        color: var(--text-muted);
        font-family: var(--font-mono);
    }}
    .source-title {{
        font-size: 0.84rem;
        color: var(--text-primary);
        font-weight: 500;
        line-height: 1.45;
        margin-bottom: 6px;
    }}
    .source-provenance {{
        font-size: 0.72rem;
        color: var(--text-muted);
        display: flex;
        align-items: center;
        gap: 4px;
    }}

    /* Medical Disclaimer Banner */
    .clinical-disclaimer {{
        background-color: var(--surface-subtle);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 0.81rem;
        color: var(--text-secondary);
        line-height: 1.55;
        margin-top: 18px;
        display: flex;
        gap: 12px;
        align-items: flex-start;
    }}
    .disclaimer-icon {{
        font-size: 1.1rem;
        line-height: 1;
        flex-shrink: 0;
        margin-top: 2px;
    }}

    /* Evaluation Metric Cards */
    .eval-card {{
        background-color: var(--surface-primary);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 20px 18px;
        text-align: center;
        box-shadow: var(--card-shadow);
        position: relative;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .eval-metric-name {{
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted);
        margin-bottom: 8px;
    }}
    .eval-score-hero {{
        font-family: var(--font-serif);
        font-size: 2.15rem;
        font-weight: 600;
        color: var(--accent-primary);
        line-height: 1.1;
        margin-bottom: 6px;
    }}
    .eval-baseline-hero {{
        font-family: var(--font-serif);
        font-size: 1.7rem;
        color: var(--text-muted);
        line-height: 1.1;
        margin-bottom: 4px;
    }}
    .eval-delta-tag {{
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 12px;
        margin: 4px auto 8px auto;
    }}
    .eval-delta-tag.positive {{
        background-color: var(--status-ready-bg);
        color: var(--status-ready-text);
        border: 1px solid var(--status-ready-border);
    }}
    .eval-delta-tag.negative {{
        background-color: #2D1A19;
        color: #E57368;
        border: 1px solid #5C2E2B;
    }}
    .eval-delta-tag.neutral {{
        background-color: var(--surface-raised);
        color: var(--text-muted);
        border: 1px solid var(--border-subtle);
    }}
    .eval-desc {{
        font-size: 0.73rem;
        color: var(--text-secondary);
        line-height: 1.45;
        margin-top: 6px;
    }}

    /* Evaluation Comparison Bar */
    .comparison-bar-container {{
        background-color: var(--surface-primary);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 18px 22px;
        margin: 18px 0;
        box-shadow: var(--card-shadow);
    }}
    .bar-row {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }}
    .bar-label {{
        width: 140px;
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--text-primary);
        flex-shrink: 0;
    }}
    .bar-track {{
        flex-grow: 1;
        height: 12px;
        background-color: var(--surface-subtle);
        border: 1px solid var(--border-subtle);
        border-radius: 6px;
        overflow: hidden;
        position: relative;
    }}
    .bar-fill-rag {{
        height: 100%;
        background-color: var(--accent-primary);
        border-radius: 5px;
        transition: width 0.5s ease;
    }}
    .bar-fill-base {{
        height: 100%;
        background-color: var(--text-muted);
        border-radius: 5px;
        opacity: 0.65;
        transition: width 0.5s ease;
    }}
    .bar-val {{
        width: 60px;
        font-family: var(--font-mono);
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--text-primary);
        text-align: right;
    }}

    /* Sidebar Utilities */
    .sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
    }}
    .sidebar-brand h2 {{
        font-size: 1.3rem;
        margin: 0;
        font-weight: 600;
    }}
    .sidebar-section-title {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin: 14px 0 6px 0;
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: var(--status-ready-bg);
        border: 1px solid var(--status-ready-border);
        color: var(--status-ready-text);
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    .status-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: currentColor;
    }}
    .status-pill.warning {{
        background-color: var(--status-warn-bg);
        border-color: var(--status-warn-border);
        color: var(--status-warn-text);
    }}

    /* Scrollbars */
    ::-webkit-scrollbar {{
        width: 6px;
        height: 6px;
    }}
    ::-webkit-scrollbar-track {{
        background: var(--bg-app);
    }}
    ::-webkit-scrollbar-thumb {{
        background: var(--border-medium);
        border-radius: 3px;
    }}
    ::-webkit-scrollbar-thumb:hover {{
        background: var(--accent-primary);
    }}

    /* Keep Streamlit's Material icon ligatures (e.g. expander arrows) rendering
       as icons — the global '*' font override above otherwise turns them into
       literal text like "keyboard_arrow_right". */
    span[data-testid="stIconMaterial"] {{
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
    }}

    #MainMenu, footer, [data-testid="stDecoration"] {{
        visibility: hidden;
    }}
</style>
"""

# Render Theme CSS
st.markdown(get_theme_css(st.session_state.theme), unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    # 1. Brand identity
    st.markdown("""
    <div class="sidebar-brand">
        <div style="width:34px; height:34px; border-radius:8px; background:var(--accent-subtle-bg); border:1px solid var(--accent-subtle-border); display:flex; align-items:center; justify-content:center; font-size:1.15rem;">🏥</div>
        <div>
            <h2 style="font-family:var(--font-serif); margin:0; line-height:1.1;">MedQA</h2>
            <div style="font-size:0.75rem; color:var(--text-muted); letter-spacing:0.04em;">CLINICAL FAQ ASSISTANT</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. Appearance Switcher (Real Dark/Light switch)
    st.markdown("<div class='sidebar-section-title'>Appearance</div>", unsafe_allow_html=True)
    theme_options = ["🌙 Dark", "☀️ Light"]
    current_idx = 0 if st.session_state.theme == "dark" else 1
    selected_theme_label = st.radio(
        "Theme",
        options=theme_options,
        index=current_idx,
        horizontal=True,
        label_visibility="collapsed",
        key="theme_radio_selector",
    )
    theme_mapped = "dark" if "Dark" in selected_theme_label else "light"
    if theme_mapped != st.session_state.theme:
        st.session_state.theme = theme_mapped
        st.rerun()

    # 3. Main Navigation
    st.markdown("<div class='sidebar-section-title'>Navigation</div>", unsafe_allow_html=True)
    is_chat = st.session_state.active_tab == "chat"
    if st.button("💬  Chat Assistant", type="primary" if is_chat else "secondary", use_container_width=True):
        if not is_chat:
            st.session_state.active_tab = "chat"
            st.rerun()

    if st.button("📊  Evaluation Results", type="primary" if not is_chat else "secondary", use_container_width=True):
        if is_chat:
            st.session_state.active_tab = "eval"
            st.rerun()

    # 4. Session Controls
    st.markdown("<div class='sidebar-section-title'>Conversation Controls</div>", unsafe_allow_html=True)
    if st.button("🔄  Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.llm_history  = []
        st.session_state.last_sources = []
        # Deliberately NO chain.reset_memory() here. The chain is shared across
        # all sessions (@st.cache_resource), so clearing its buffer would wipe
        # every other active user's conversation as well.
        st.rerun()

    st.markdown("---")

    # 5. System Health Status
    st.markdown("<div class='sidebar-section-title'>System Status</div>", unsafe_allow_html=True)
    if st.session_state.chain_loaded:
        st.markdown("""
        <div class="status-pill">
            <span class="status-dot"></span>
            <span>RAG System Operational</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-pill warning">
            <span class="status-dot"></span>
            <span>Initializing Engine...</span>
        </div>
        """, unsafe_allow_html=True)

    # 6. Technical Specifications (Collapsible)
    with st.expander("Technical Architecture", expanded=False):
        st.markdown("""
        <div style="font-size:0.77rem; line-height:1.7; color:var(--text-secondary);">
            <b style="color:var(--text-primary)">Knowledge Source</b><br>
            NIH MedQuAD &middot; 16.4k verified records<br><br>
            <b style="color:var(--text-primary)">Inference Engine</b><br>
            GPT-OSS 20B via Groq<br><br>
            <b style="color:var(--text-primary)">Embedding Model</b><br>
            all-MiniLM-L6-v2 (384-dim, Normalized)<br><br>
            <b style="color:var(--text-primary)">Vector Index</b><br>
            FAISS (CPU Cosine Similarity)<br><br>
            <b style="color:var(--text-primary)">Evaluation Suite</b><br>
            RAGAS Framework (Faithfulness A/B)
        </div>
        """, unsafe_allow_html=True)

    # 7. Update Changelog
    with st.expander("Version 3.0 Changelog", expanded=False):
        st.markdown("""
        <div style="font-size:0.74rem; line-height:1.55; color:var(--text-secondary);">
            <div style="margin-bottom: 8px;">
                <b><u>Version 3.0</u></b><br>
                <b>Refined UI:</b> Seamless light and dark mode integration.<br>
                <b>Performance:</b> Reduced latency via optimized API calls.
        </div>
        <div>
            <b><u>Version 2.0</u></b><br>
            <b>Query Rewriter:</b> LLM-powered medical spell correction.<br>
            <b>Three-State Detection:</b> Reliable (&ge;0.70), Insufficient (0.35&ndash;0.69), Out-of-Domain (&lt;0.35).<br>
            <b>Clinical Design System:</b> Dual-theme graphite & ivory palette.<br>
            <b>Evidence Panel:</b> Grounded citation attribution.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 8. Dynamic File Modified Timestamp
    try:
        mod_time = os.path.getmtime(os.path.abspath(__file__))
        date_str = datetime.fromtimestamp(mod_time).strftime("%d/%m/%Y")
    except Exception:
        date_str = datetime.now().strftime("%d/%m/%Y")

    st.markdown(f"<div style='font-size:0.7rem; color:var(--text-muted); font-style:italic; margin-top:14px; text-align:center;'>Last updated on {date_str}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# APPLICATION MASTHEAD
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>MedQA Clinical Knowledge Assistant</h1>
    <div class="app-subtitle">Evidence-grounded medical Q&amp;A powered by NIH MedQuAD retrieval</div>
    <span class="app-feature-pill">RAG &middot; NIH MedQuAD &middot; FAISS &middot; RAGAS</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TAB: CHAT ASSISTANT
# ─────────────────────────────────────────────
if st.session_state.active_tab == "chat":

    # Lazy-load RAG chain on first access
    if not st.session_state.chain_loaded:
        with st.spinner("Connecting to clinical retrieval pipeline..."):
            try:
                st.session_state.chain = load_chain()
                st.session_state.chain_loaded = True
            except Exception as e:
                st.error(f"Error initializing RAG chain: {e}")
                st.stop()

    # Two-column layout: 7 parts conversation, 4 parts evidence panel
    col_chat, col_sources = st.columns([7, 4], gap="large")

    with col_chat:
        st.markdown("""
        <div class="section-lead">
            <h2>Clinical Conversation</h2>
            <span class="section-lead-badge">Peer-Reviewed Guidance</span>
        </div>
        """, unsafe_allow_html=True)

        # Empty State
        if not st.session_state.chat_history:
            st.markdown("""
            <div class="empty-welcome-card">
                <div style="font-size:2.2rem; margin-bottom:8px;">🩺</div>
                <h3>Welcome to MedQA Assistant</h3>
                <p>
                    Ask clinical questions regarding symptoms, treatments, diagnosis, or preventative care.
                    All responses are synthesized exclusively from verified NIH MedQuAD documentation.
                </p>
                <div style="font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:var(--text-muted); margin-bottom:12px;">Suggested Medical Inquiries</div>
            </div>
            """, unsafe_allow_html=True)

            suggestions = [
                "What are the symptoms of asthma?",
                "How is hypertension treated?",
                "How can I prevent Type 2 Diabetes?",
                "How is pneumonia diagnosed?",
            ]
            s_cols = st.columns(2)
            for i, sug in enumerate(suggestions):
                if s_cols[i % 2].button(sug, key=f"empty_sug_{i}", use_container_width=True):
                    with st.spinner("Retrieving verified NIH documentation..."):
                        result = st.session_state.chain.ask(
                            sug, history=st.session_state.llm_history
                        )
                    st.session_state.llm_history = result["history"]
                    st.session_state.chat_history.append({
                        "question":      sug,
                        "answer":        result["answer"],
                        "fallback":      result["fallback"],
                        "sources":       result["sources"],
                        "fallback_type": result.get("fallback_type")
                    })
                    st.session_state.last_sources = result["sources"]
                    st.rerun()

        # Render Active Conversation
        else:
            for idx, turn in enumerate(st.session_state.chat_history):
                # 1. User Message (Safe Escaping)
                safe_q = html.escape(turn['question'])
                st.markdown(f"""
                <div class="chat-message-row user-row">
                    <div class="chat-bubble user-bubble">
                        <div class="bubble-role-bar">
                            <span class="bubble-role-name">
                                <span>👤</span> Patient Inquiry
                            </span>
                        </div>
                        <div class="bubble-body" style="font-weight:500;">{safe_q}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # 2. Assistant Message
                if turn.get("fallback"):
                    fallback_type = turn.get("fallback_type", "insufficient")
                    safe_ans = html.escape(turn['answer'])
                    if fallback_type == "out_of_domain":
                        st.markdown(f"""
                        <div class="chat-message-row assistant-row">
                            <div class="out-of-domain-bubble">
                                <div class="out-of-domain-title">
                                    <span>🚫</span> Beyond Clinical Scope
                                </div>
                                <div class="bubble-body">{safe_ans}</div>
                                <div style="font-size:0.74rem; color:var(--text-muted); margin-top:8px;">
                                    MedQA is strictly constrained to healthcare queries within the NIH MedQuAD dataset.
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="chat-message-row assistant-row">
                            <div class="insufficient-bubble">
                                <div class="insufficient-title">
                                    <span>⚠️</span> Insufficient Medical Evidence
                                </div>
                                <div class="bubble-body">{safe_ans}</div>
                                <div style="font-size:0.74rem; color:var(--text-muted); margin-top:8px;">
                                    The similarity threshold was not met for this specific query. Please consult a licensed physician.
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    # Grounded clinical response (with safe Markdown support)
                    rendered_body = markdown.markdown(turn['answer'])
                    st.markdown(f"""
                    <div class="chat-message-row assistant-row">
                        <div class="chat-bubble assistant-bubble">
                            <div class="bubble-role-bar">
                                <span class="bubble-role-name">
                                    <span>🩺</span> MedQA Clinical Assistant
                                </span>
                                <span class="grounded-badge">✓ NIH MedQuAD Grounded</span>
                            </div>
                            <div class="bubble-body">
                                {rendered_body}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Question Composer Form (Side-by-side input and submit button)
        with st.form(key="chat_composer_form", clear_on_submit=True):
            f_col1, f_col2 = st.columns([5, 1], gap="small")
            with f_col1:
                user_input = st.text_input(
                    "Clinical Question Input",
                    placeholder="Type your medical inquiry (e.g. What are the symptoms of Type 2 Diabetes?)...",
                    label_visibility="collapsed",
                )
            with f_col2:
                submitted = st.form_submit_button("Ask →", use_container_width=True, type="primary")

        # Quick suggestions bar if conversation is active
        if st.session_state.chat_history:
            st.markdown("<div style='font-size:0.75rem; color:var(--text-muted); margin:8px 0 6px 2px;'>Explore related clinical topics:</div>", unsafe_allow_html=True)
            quick_suggs = [
                ("Asthma Symptoms", "What are the symptoms of asthma?"),
                ("Hypertension Treatment", "How is hypertension treated?"),
                ("Diabetes Prevention", "How can I prevent Type 2 Diabetes?"),
                ("Pneumonia Diagnosis", "How is pneumonia diagnosed?"),
            ]
            q_cols = st.columns(4)
            for i, (label, query) in enumerate(quick_suggs):
                if q_cols[i].button(label, key=f"quick_sug_{i}", use_container_width=True, help=query):
                    with st.spinner("Retrieving verified NIH documentation..."):
                        result = st.session_state.chain.ask(
                            query, history=st.session_state.llm_history
                        )
                    st.session_state.llm_history = result["history"]
                    st.session_state.chat_history.append({
                        "question":      query,
                        "answer":        result["answer"],
                        "fallback":      result["fallback"],
                        "sources":       result["sources"],
                        "fallback_type": result.get("fallback_type")
                    })
                    st.session_state.last_sources = result["sources"]
                    st.rerun()

        # Handle user submission
        if submitted and user_input.strip():
            with st.spinner("Searching verified NIH medical database..."):
                result = st.session_state.chain.ask(
                    user_input.strip(), history=st.session_state.llm_history
                )
            st.session_state.llm_history = result["history"]
            st.session_state.chat_history.append({
                "question":      user_input.strip(),
                "answer":        result["answer"],
                "fallback":      result["fallback"],
                "sources":       result["sources"],
                "fallback_type": result.get("fallback_type")
            })
            st.session_state.last_sources = result["sources"]
            st.rerun()

        # Restrained Clinical Disclaimer
        st.markdown("""
        <div class="clinical-disclaimer">
            <span class="disclaimer-icon">⚕️</span>
            <div>
                <b>Clinical Notice & Disclaimer:</b> This system is designed solely for educational and informational reference using NIH MedQuAD documentation. It does not offer clinical diagnoses, personalized treatment recommendations, or emergency services. Always consult a licensed healthcare professional for medical questions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # RIGHT COLUMN: RETRIEVED SOURCES EVIDENCE PANEL
    # ─────────────────────────────────────────────
    with col_sources:
        sources = st.session_state.last_sources
        count_label = f"{len(sources)} Chunks Grounded" if sources else "Awaiting Query"

        st.markdown(f"""
        <div class="section-lead">
            <h2>Retrieved Evidence</h2>
            <span class="section-lead-badge">{count_label}</span>
        </div>
        """, unsafe_allow_html=True)

        if not sources:
            st.markdown("""
            <div class="empty-welcome-card" style="padding: 24px 16px;">
                <div style="font-size:1.8rem; margin-bottom:8px;">📄</div>
                <h3 style="font-size:1.1rem;">Evidence Traceability</h3>
                <p style="font-size:0.82rem; margin-bottom:0;">
                    When a question is processed, the exact NIH MedQuAD source chunks retrieved by FAISS to ground the response will appear here.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:12px;">
                Citations retrieved from the National Institutes of Health (NIH) MedQuAD corpus:
            </div>
            """, unsafe_allow_html=True)

            for idx, src in enumerate(sources):
                qtype    = html.escape(src.get("qtype", "General").capitalize())
                question = html.escape(src.get("original_question", "N/A"))
                source_id = html.escape(src.get("source", "NIH MedQuAD"))

                st.markdown(f"""
                <div class="source-item">
                    <div class="source-header-row">
                        <span class="source-pill">{qtype}</span>
                        <span class="source-num">REF #{idx + 1}</span>
                    </div>
                    <div class="source-title">{question}</div>
                    <div class="source-provenance">
                        <span>🏛️</span> {source_id} &middot; Verified Record
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div style="font-size:0.73rem; color:var(--text-muted); line-height:1.5; margin-top:8px; border-top:1px solid var(--border-subtle); padding-top:8px;">
                🔒 Zero-Guessing Guarantee: All answer elements above are strictly bounded by these retrieved NIH documents.
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TAB: EVALUATION RESULTS
# ─────────────────────────────────────────────
elif st.session_state.active_tab == "eval":

    st.markdown("""
    <div class="section-lead">
        <h2>RAGAS Benchmark Evaluation</h2>
        <span class="section-lead-badge">A/B Performance Assessment</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="color:var(--text-secondary); font-size:0.88rem; margin-bottom:20px; line-height:1.5;">
        Quantitative evaluation measuring factual grounding and hallucination prevention. Compares the <b>MedQA RAG System</b> against a <b>Zero-Shot Baseline LLM</b> without retrieval across 50 clinical benchmark queries.
    </div>
    """, unsafe_allow_html=True)

    # Locate results directory safely
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eval_results")
    if not os.path.exists(RESULTS_DIR):
        RESULTS_DIR = "data/eval_results"

    existing_results = []
    if os.path.exists(RESULTS_DIR):
        existing_results = sorted(
            [f for f in os.listdir(RESULTS_DIR) if f.startswith("scores_") and f.endswith(".json")],
            reverse=True,
        )

    if not existing_results:
        st.info("No historical evaluation runs discovered in data/eval_results. Execute `python eval.py --sample-size 50` from the workspace to generate benchmark data.")
    else:
        # Selector and Run Details
        sel_col1, sel_col2 = st.columns([2, 3])
        with sel_col1:
            selected_run = st.selectbox(
                "Select Evaluation Run",
                options=existing_results,
                format_func=lambda x: f"Run {x.replace('scores_', '').replace('.json', '')}",
            )

        if selected_run:
            run_file_path = os.path.join(RESULTS_DIR, selected_run)
            try:
                with open(run_file_path, "r", encoding="utf-8") as f:
                    past_data = json.load(f)
                st.session_state["eval_rag"]      = past_data.get("rag_scores", {})
                st.session_state["eval_baseline"] = past_data.get("baseline_scores", {})
                eval_sample_size = past_data.get("eval_size", 50)
                eval_metric_focus = past_data.get("metric", "Faithfulness")
            except Exception as e:
                st.error(f"Error reading {selected_run}: {e}")

        with sel_col2:
            st.markdown(f"""
            <div style="background:var(--surface-primary); border:1px solid var(--border-subtle); border-radius:10px; padding:10px 16px; margin-top:25px; display:flex; gap:16px; align-items:center; flex-wrap:wrap;">
                <div style="font-size:0.75rem;"><b style="color:var(--text-primary)">Benchmark Size:</b> {eval_sample_size} Questions</div>
                <div style="font-size:0.75rem;"><b style="color:var(--text-primary)">Judge Model:</b> GPT-OSS 20B (Groq)</div>
                <div style="font-size:0.75rem;"><b style="color:var(--text-primary)">Target Metric:</b> {eval_metric_focus}</div>
            </div>
            """, unsafe_allow_html=True)

    # Metric Cards Display
    if "eval_rag" in st.session_state:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        rag_s  = st.session_state.get("eval_rag", {})
        base_s = st.session_state.get("eval_baseline", {})

        metrics_meta = [
            ("Faithfulness", "faithfulness", "Measures whether the generated medical response is strictly grounded in retrieved NIH context (prevents hallucinations)."),
            ("Answer Correctness", "answer_correctness", "Measures clinical accuracy and factual alignment against verified NIH reference answers."),
            ("Context Precision", "context_precision", "Measures the signal-to-noise ratio and relevance of chunks retrieved from the FAISS vectorstore."),
        ]

        st.markdown("""
        <div style="font-size:0.85rem; font-weight:600; text-transform:uppercase; letter-spacing:0.07em; color:var(--text-muted); margin-bottom:12px;">
            🤖 MedQA RAG System vs. Zero-Shot Baseline
        </div>
        """, unsafe_allow_html=True)

        m_cols = st.columns(3)
        rag_faithfulness_val = 0.0
        base_faithfulness_val = 0.0

        for idx, (label, key, description) in enumerate(metrics_meta):
            rag_val  = rag_s.get(key, "N/A")
            base_val = base_s.get(key, "N/A")

            # Check if float or string
            is_numeric = isinstance(rag_val, (int, float)) and isinstance(base_val, (int, float))

            if is_numeric:
                delta = float(rag_val) - float(base_val)
                pct_delta = ((delta / base_val) * 100) if base_val != 0 else 0
                arrow = "↑" if delta >= 0 else "↓"
                delta_class = "positive" if delta >= 0 else "negative"
                delta_html = f"<div class='eval-delta-tag {delta_class}'>{arrow} {abs(delta):.4f} ({arrow}{abs(pct_delta):.1f}%) vs baseline</div>"
                rag_display = f"{rag_val:.4f}"
                base_display = f"{base_val:.4f}"

                if key == "faithfulness":
                    rag_faithfulness_val = float(rag_val)
                    base_faithfulness_val = float(base_val)
            else:
                rag_display = str(rag_val)
                base_display = str(base_val)
                delta_html = "<div class='eval-delta-tag neutral'>Not evaluated in run</div>"

            with m_cols[idx]:
                st.markdown(f"""
                <div class="eval-card">
                    <div>
                        <div class="eval-metric-name">{label}</div>
                        <div class="eval-score-hero">{rag_display}</div>
                        {delta_html}
                    </div>
                    <div>
                        <div style="font-size:0.75rem; color:var(--text-muted); margin-bottom:2px;">Baseline LLM (No RAG)</div>
                        <div class="eval-baseline-hero">{base_display}</div>
                        <div class="eval-desc">{description}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Comparative Visualization Bar
        if rag_faithfulness_val > 0 and base_faithfulness_val > 0:
            rag_pct = min(100, int(rag_faithfulness_val * 100))
            base_pct = min(100, int(base_faithfulness_val * 100))
            st.markdown(f"""
            <div class="comparison-bar-container">
                <div style="font-size:0.85rem; font-weight:600; margin-bottom:12px; color:var(--text-primary)">
                    Faithfulness Benchmark Visualizer (0.00 &ndash; 1.00 Scale)
                </div>
                <div class="bar-row">
                    <span class="bar-label">MedQA RAG System</span>
                    <div class="bar-track">
                        <div class="bar-fill-rag" style="width: {rag_pct}%;"></div>
                    </div>
                    <span class="bar-val">{rag_faithfulness_val:.4f}</span>
                </div>
                <div class="bar-row">
                    <span class="bar-label">Baseline LLM</span>
                    <div class="bar-track">
                        <div class="bar-fill-base" style="width: {base_pct}%;"></div>
                    </div>
                    <span class="bar-val">{base_faithfulness_val:.4f}</span>
                </div>
                <div style="font-size:0.74rem; color:var(--text-muted); margin-top:8px;">
                    Grounding with FAISS vector retrieval produces a +{(rag_faithfulness_val - base_faithfulness_val):.4f} factual accuracy gain over non-grounded generations.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Detailed Evaluation CSV Table
        csv_results = []
        if os.path.exists(RESULTS_DIR):
            csv_results = sorted(
                [f for f in os.listdir(RESULTS_DIR) if f.startswith("eval_results_") and f.endswith(".csv")],
                reverse=True,
            )

        if csv_results:
            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
            st.markdown("""
            <div class="section-lead">
                <h2>Detailed Per-Question Results</h2>
                <span class="section-lead-badge">Record Level Breakdown</span>
            </div>
            """, unsafe_allow_html=True)

            selected_ts = selected_run.replace("scores_", "").replace(".json", "") if existing_results else ""
            matching_csv = f"eval_results_{selected_ts}.csv"
            csv_to_load = matching_csv if matching_csv in csv_results else csv_results[0]
            csv_full_path = os.path.join(RESULTS_DIR, csv_to_load)

            try:
                display_df = pd.read_csv(csv_full_path)
                st.dataframe(display_df, use_container_width=True, height=360)

                csv_bytes = display_df.to_csv(index=False).encode("utf-8")
                download_filename = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

                st.download_button(
                    label="⬇️  Download Evaluation Results (CSV)",
                    data=csv_bytes,
                    file_name=download_filename,
                    mime="text/csv",
                    type="secondary",
                )
            except Exception as e:
                st.error(f"Error loading evaluation CSV ({csv_to_load}): {e}")