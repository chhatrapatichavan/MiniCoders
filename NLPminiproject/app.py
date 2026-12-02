from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from model import NgramLanguageModel
from preprocessing import CorpusError, load_emma_tokens


st.set_page_config(
    page_title="NLP Explorer · Next Word Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Preparing Jane Austen's Emma corpus...")
def load_model() -> NgramLanguageModel:
    """Load the corpus and build its n-gram counts once per app process."""
    return NgramLanguageModel(load_emma_tokens())


ghost_text_area = components.declare_component(
    "next_word_ghost_text",
    path=str(Path(__file__).parent / "ghost_input"),
)


def append_suggestion(word: str) -> None:
    """Append a selected model prediction to the current sentence."""
    current = st.session_state.get("sentence_input", "").strip()
    st.session_state.sentence_input = f"{current} {word}".strip()
    st.session_state.predictions = []
    st.session_state.prediction_sentence = ""


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root {
      --green:#087443; --green-dark:#075b36; --mint:#e1f3e8;
      --paper:#fafcfa; --ink:#172321; --muted:#63736d; --line:#dce7df;
      --white:#fff;
    }
    html { scroll-behavior:smooth; }
    .stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] { background:#f1f7f2; border-right:1px solid var(--line); }
    .block-container { max-width:1160px; padding:0 2.5rem 3.5rem; }
    .topbar { display:flex; align-items:center; justify-content:space-between; padding:1.05rem 0;
      border-bottom:1px solid var(--line); margin-bottom:2.5rem; }
    .brand { display:flex; align-items:center; gap:.65rem; color:var(--ink); font-weight:700; font-size:1rem; }
    .brand-mark { width:34px; height:34px; display:grid; place-items:center; background:var(--mint); color:var(--green); border-radius:50%; font-size:1.15rem; }
    .navlinks { display:flex; gap:1.8rem; align-items:center; }
    .navlinks a { color:#4d5e56; text-decoration:none; font-size:.88rem; font-weight:600; }
    .navlinks a:hover { color:var(--green); }
    .hero { display:grid; grid-template-columns:1.07fr .93fr; gap:2.5rem; align-items:center; padding:1.1rem 0 2.9rem; }
    .eyebrow { display:inline-flex; gap:.5rem; align-items:center; color:var(--green); font-size:.76rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
    .eyebrow:before { content:''; width:22px; height:1px; background:var(--green); }
    .hero h1 { font:700 clamp(2.7rem,5vw,4.25rem)/1.05 'Playfair Display',Georgia,serif; letter-spacing:-.035em; margin:.8rem 0 1rem; color:var(--ink); }
    .hero h1 span { color:var(--green); }
    .hero-copy { color:var(--muted); font-size:1.06rem; line-height:1.75; max-width:510px; margin:0; }
    .hero-meta { margin-top:1.5rem; display:flex; gap:1.2rem; color:#51665b; font-size:.82rem; font-weight:600; }
    .hero-meta span { display:flex; gap:.45rem; align-items:center; }
    .hero-art { min-height:300px; border:1px solid var(--line); background:#f0f7f1; position:relative; overflow:hidden; display:grid; place-items:center; }
    .hero-art:after { content:''; position:absolute; width:260px; height:260px; border:1px solid #cfe3d4; border-radius:50%; right:-70px; top:-115px; }
    .hero-art svg { width:min(100%,490px); height:auto; position:relative; z-index:1; }
    .section-kicker { color:var(--green); font-size:.75rem; letter-spacing:.13em; text-transform:uppercase; font-weight:700; margin:0 0 .5rem; }
    .section-title { font:700 1.8rem/1.2 'Playfair Display',Georgia,serif; color:var(--ink); margin:0; }
    .section-desc { color:var(--muted); margin:.45rem 0 1.3rem; font-size:.94rem; }
    .predict-panel { padding:1.6rem; background:var(--white); border:1px solid var(--line); box-shadow:0 12px 30px rgba(23,35,33,.045); }
    .editor-label { font-size:.78rem; font-weight:700; color:#52645a; margin-bottom:.5rem; }
    .suggestion-heading { display:flex; align-items:baseline; justify-content:space-between; margin-top:1.6rem; }
    .suggestion-heading strong { color:var(--ink); font-size:1rem; }
    .suggestion-heading span { color:var(--muted); font-size:.8rem; }
    .workflow { display:grid; grid-template-columns:repeat(4,1fr); gap:0; margin-top:1.3rem; border:1px solid var(--line); background:var(--white); }
    .workflow-step { padding:1.25rem 1.2rem; min-height:145px; position:relative; }
    .workflow-step + .workflow-step { border-left:1px solid var(--line); }
    .step-icon { color:var(--green); font-size:1.3rem; margin-bottom:.75rem; }
    .step-num { font-size:.68rem; letter-spacing:.1em; color:#839188; font-weight:700; }
    .workflow-step h3 { font-size:.95rem; margin:.35rem 0; color:var(--ink); }
    .workflow-step p { font-size:.8rem; color:var(--muted); line-height:1.5; margin:0; }
    .model-note { margin-top:1rem; color:var(--muted); font-size:.84rem; line-height:1.6; }
    .stats-row { display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--line); border-bottom:1px solid var(--line); margin:1.3rem 0 2.5rem; }
    .stat { padding:.95rem .8rem; }
    .stat + .stat { border-left:1px solid var(--line); }
    .stat-label { color:var(--muted); font-size:.75rem; }
    .stat-value { color:var(--ink); font-size:1.2rem; font-weight:700; margin-top:.25rem; }
    .footer { display:flex; justify-content:space-between; align-items:center; padding:1.5rem 0 .3rem; border-top:1px solid var(--line); margin-top:3rem; color:var(--muted); font-size:.82rem; }
    div[data-testid="stButton"] > button { border-radius:3px; font-weight:650; min-height:2.7rem; }
    div[data-testid="stButton"] > button[kind="primary"] { background:var(--green); border-color:var(--green); }
    div[data-testid="stButton"] > button[kind="primary"]:hover { background:var(--green-dark); border-color:var(--green-dark); }
    div[data-testid="stButton"] > button:not([kind="primary"]) { color:var(--green); border-color:#c7dfce; background:#f2faf4; }
    div[data-testid="stButton"] > button:not([kind="primary"]):hover { border-color:var(--green); background:var(--mint); }
    @media(max-width:760px) {
      .block-container { padding:0 1.15rem 2.5rem; }
      .topbar { margin-bottom:1.5rem; } .navlinks { gap:.8rem; } .navlinks a { font-size:.76rem; }
      .hero { grid-template-columns:1fr; gap:1.3rem; padding-top:.4rem; }
      .hero-art { min-height:220px; } .workflow { grid-template-columns:repeat(2,1fr); }
      .workflow-step:nth-child(3) { border-left:0; border-top:1px solid var(--line); }
      .workflow-step:nth-child(4) { border-top:1px solid var(--line); }
    }
    @media(max-width:480px) { .navlinks a:nth-child(2) { display:none; } .stats-row { grid-template-columns:repeat(2,1fr); } .stat:nth-child(3) { border-left:0; border-top:1px solid var(--line); } .stat:nth-child(4) { border-top:1px solid var(--line); } .predict-panel { padding:1.15rem; } }
    </style>
    <div class="topbar">
      <div class="brand"><span class="brand-mark">🧠</span><span>NLP Explorer</span></div>
      <nav class="navlinks"><a href="#home">Home</a><a href="#about">About</a><a href="#how-it-works">How It Works</a></nav>
    </div>
    <section id="home" class="hero">
      <div>
        <div class="eyebrow">Statistical language modeling</div>
        <h1>Next Word<br>Prediction using <span>NLP</span></h1>
        <p class="hero-copy">Predict the next possible words using Bigram and Trigram Language Models. Explore how context gives language its rhythm.</p>
        <div class="hero-meta"><span>↗ Corpus-trained</span><span>◈ Bigram + Trigram</span></div>
      </div>
      <div class="hero-art" aria-label="Illustration of a brain and suggested next words">
        <svg viewBox="0 0 500 300" role="img" aria-hidden="true">
          <path d="M78 203 C113 157 134 151 176 150 M321 149 C366 149 389 160 425 204" fill="none" stroke="#bfd8c5" stroke-width="2" stroke-dasharray="5 7"/>
          <circle cx="248" cy="143" r="91" fill="#e1f3e8"/>
          <path d="M248 85c-22-27-61-10-57 20-27 4-34 39-11 53-12 26 11 48 35 41 9 28 42 25 44 0V99c0-7-4-11-11-14zm6 0c22-27 61-10 57 20 27 4 34 39 11 53 12 26-11 48-35 41-9 28-42 25-44 0V99c0-7 4-11 11-14z" fill="#087443"/>
          <path d="M217 111c15 1 18 12 16 24m-38 12c15-6 26 0 29 13m-25 23c12-10 23-8 31 0m53-72c-15 1-18 12-16 24m38 12c-15-6-26 0-29 13m25 23c-12-10-23-8-31 0" fill="none" stroke="#d8efe0" stroke-width="4" stroke-linecap="round"/>
          <rect x="22" y="188" width="116" height="39" rx="4" fill="#fff" stroke="#cfe1d3"/><text x="38" y="213" font-size="15" font-family="DM Sans, sans-serif" fill="#52645a">I am feeling</text>
          <rect x="352" y="72" width="117" height="38" rx="4" fill="#fff" stroke="#cfe1d3"/><circle cx="369" cy="91" r="4" fill="#087443"/><text x="381" y="96" font-size="14" font-family="DM Sans, sans-serif" fill="#172321">curious</text>
          <rect x="365" y="122" width="104" height="38" rx="4" fill="#fff" stroke="#cfe1d3"/><circle cx="382" cy="141" r="4" fill="#5da879"/><text x="394" y="146" font-size="14" font-family="DM Sans, sans-serif" fill="#172321">hopeful</text>
          <rect x="342" y="172" width="127" height="38" rx="4" fill="#fff" stroke="#cfe1d3"/><circle cx="359" cy="191" r="4" fill="#8dbd9c"/><text x="371" y="196" font-size="14" font-family="DM Sans, sans-serif" fill="#172321">optimistic</text>
          <text x="207" y="267" font-size="12" letter-spacing="2" font-family="DM Sans, sans-serif" fill="#63806d">CONTEXT → POSSIBILITY</text>
        </svg>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

try:
    language_model = load_model()
except CorpusError as error:
    st.error(str(error))
    st.info("The app needs the NLTK Gutenberg corpus, including austen-emma.txt, to make predictions.")
    st.stop()
except Exception:
    st.error("The language model could not be initialized. Please restart the app and try again.")
    st.stop()

stats = language_model.statistics
st.markdown('<section id="about"><div class="section-kicker">The source material</div><h2 class="section-title">A model grounded in literature</h2><p class="section-desc">Word patterns learned from Jane Austen’s <em>Emma</em>, part of the NLTK Gutenberg corpus.</p></section>', unsafe_allow_html=True)
stat_items = (("Corpus tokens", stats["tokens"]), ("Unique words", stats["unique_words"]), ("Bigram occurrences", stats["bigrams"]), ("Trigram occurrences", stats["trigrams"]))
stat_html = '<div class="stats-row">' + ''.join(f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value:,}</div></div>' for label, value in stat_items) + '</div>'
st.markdown(stat_html, unsafe_allow_html=True)

st.markdown('<div class="predict-panel"><div class="section-kicker">Start exploring</div><h2 class="section-title">Try a Sentence</h2><p class="section-desc">Enter a phrase to see predictions update as you type.</p><div class="editor-label">YOUR SENTENCE</div></div>', unsafe_allow_html=True)
if "sentence_input" not in st.session_state:
    st.session_state.sentence_input = ""
if "predictions" not in st.session_state:
    st.session_state.predictions = []
if "prediction_sentence" not in st.session_state:
    st.session_state.prediction_sentence = ""
# The embedded editor preserves the existing inline next-word ghost suggestion and keyboard acceptance.
sentence = st.session_state.sentence_input.strip()
if sentence:
    st.session_state.predictions = language_model.predict_next_words(sentence, top_k=5)
    st.session_state.prediction_sentence = sentence
elif not sentence:
    st.session_state.predictions = []
    st.session_state.prediction_sentence = ""

ghost_text_area(
    value=st.session_state.sentence_input,
    suggestion=st.session_state.predictions[0] if st.session_state.predictions else "",
    placeholder="e.g. I am",
    height=126,
    key="sentence_input",
)
action_cols = st.columns([1, 5])
with action_cols[0]:
    if st.button("➤  Predict", type="primary", use_container_width=True):
        phrase = st.session_state.sentence_input.strip()
        st.session_state.predictions = language_model.predict_next_words(phrase, top_k=5) if phrase else []
        st.session_state.prediction_sentence = phrase
        st.rerun()

if st.session_state.prediction_sentence == st.session_state.sentence_input.strip() and st.session_state.prediction_sentence:
    if st.session_state.predictions:
        st.markdown('<div class="suggestion-heading"><strong>Suggested next words</strong><span>Ranked from the corpus · select to continue</span></div>', unsafe_allow_html=True)
        suggestion_columns = st.columns(5)
        for column, word in zip(suggestion_columns, st.session_state.predictions):
            with column:
                st.button(word, key=f"suggestion_{word}", use_container_width=True, on_click=append_suggestion, args=(word,))
    else:
        st.info("No matching next word was found in the corpus for this context. Try a different phrase.")

st.markdown('<section id="how-it-works" style="margin-top:3.2rem"><div class="section-kicker">From text to insight</div><h2 class="section-title">How it works</h2><p class="section-desc">A simple statistical pipeline turns language context into useful suggestions.</p></section>', unsafe_allow_html=True)
steps = (("▤", "01", "Text Corpus", "A collection of text data from Austen’s Emma."), ("⌘", "02", "N-gram Models", "Bigram and trigram frequencies capture local patterns."), ("✳", "03", "Prediction", "The most likely continuation is ranked from context."), ("↗", "04", "Explore", "Discover how language patterns shape what comes next."))
flow_html = '<div class="workflow">' + ''.join(f'<article class="workflow-step"><div class="step-icon">{icon}</div><div class="step-num">STEP {num}</div><h3>{title}</h3><p>{desc}</p></article>' for icon, num, title, desc in steps) + '</div>'
st.markdown(flow_html, unsafe_allow_html=True)
st.markdown('<p class="model-note">A matching trigram context is preferred. When it has no candidates, the model falls back to the final-word bigram.</p><footer class="footer"><span>Smarter Language. Better Predictions.</span><span>NLP Explorer · Jane Austen’s Emma</span></footer>', unsafe_allow_html=True)
