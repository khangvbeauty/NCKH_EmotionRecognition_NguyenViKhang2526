#!/usr/bin/env python3
"""
🎤 EMOTIDETECT - BEAUTIFUL EMOTION AI
✅ Modern design adapted from reference
✅ Tailwind-inspired dark theme
✅ Glassmorphism + animations
✅ Real emotion detection
"""

import streamlit as st
import numpy as np
from pathlib import Path
import sys
import plotly.graph_objects as go
from datetime import datetime
import tempfile
import os
import librosa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))

try:
    from emotion_predictor import EmotionPredictor
except:
    st.error("❌ emotion_predictor.py not found")
    st.stop()

st.set_page_config(
    page_title="EmotiDetect - Emotion Detection",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ===== BEAUTIFUL DESIGN - GLASSMORPHISM + ANIMATIONS =====
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * {
        font-family: 'Inter', sans-serif !important;
        color-scheme: dark !important;
    }

    /* ===== BACKGROUND ===== */
    html, body, [class*="css"], .stApp {
        background: linear-gradient(135deg, #0a0e18 0%, #12171f 50%, #0a0e18 100%) !important;
        color: #e0e6f0 !important;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMainBlockContainer"],
    .main {
        background: linear-gradient(135deg, #0a0e18 0%, #12171f 50%, #0a0e18 100%) !important;
    }

    /* ===== ANIMATIONS ===== */
    @keyframes gradient-x {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }

    @keyframes slide-up-fade {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulse-soft {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.8; transform: scale(1.02); }
    }

    @keyframes glow {
        0%, 100% { box-shadow: 0 0 20px rgba(0, 255, 159, 0.3); }
        50% { box-shadow: 0 0 40px rgba(0, 255, 159, 0.6); }
    }

    .animate-gradient-x {
        animation: gradient-x 4s ease infinite;
        background-size: 200% 200%;
    }

    .animate-slide-up {
        animation: slide-up-fade 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        opacity: 0;
    }

    .delay-100 { animation-delay: 100ms; }
    .delay-200 { animation-delay: 200ms; }
    .delay-300 { animation-delay: 300ms; }

    /* ===== GLASSMORPHISM ===== */
    .glass-card {
        background-color: rgba(18, 23, 31, 0.4) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
    }

    .glass-card-hover {
        transition: all 0.3s ease !important;
    }

    .glass-card-hover:hover {
        background-color: rgba(18, 23, 31, 0.6) !important;
        border-color: rgba(0, 255, 159, 0.3) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3) !important;
    }

    /* ===== TEXT COLORS ===== */
    p, span, label, div, li {
        color: #e0e6f0 !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    /* ===== BUTTONS ===== */
    .stButton > button {
        background: linear-gradient(135deg, #00ff9f 0%, #00e5cc 100%) !important;
        color: #0a0e18 !important;
        border: none !important;
        padding: 12px 28px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0, 255, 159, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 255, 159, 0.5) !important;
    }

    /* ===== FILE UPLOADER ===== */
    .stFileUploader {
        border: 2px dashed rgba(0, 255, 159, 0.3) !important;
        border-radius: 16px !important;
        padding: 30px !important;
        background: rgba(0, 255, 159, 0.03) !important;
        transition: all 0.3s ease !important;
    }

    .stFileUploader:hover {
        border-color: rgba(0, 255, 159, 0.6) !important;
        background: rgba(0, 255, 159, 0.08) !important;
        box-shadow: 0 0 20px rgba(0, 255, 159, 0.15) !important;
    }

    /* ===== TABS ===== */
    [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
    }

    [data-baseweb="tab"] {
        background: transparent !important;
        color: rgba(224, 230, 240, 0.6) !important;
        border-bottom: 2px solid transparent !important;
        transition: all 0.3s ease !important;
    }

    [aria-selected="true"] {
        border-bottom-color: #00ff9f !important;
        color: #00ff9f !important;
        text-shadow: 0 0 10px rgba(0, 255, 159, 0.3) !important;
    }

    /* ===== PROGRESS & METRICS ===== */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00ff9f 0%, #00e5cc 100%) !important;
        animation: gradient-x 3s ease infinite !important;
        background-size: 200% 200%;
    }

    .stMetric {
        background: rgba(18, 23, 31, 0.5) !important;
        border: 1px solid rgba(0, 255, 159, 0.15) !important;
        border-left: 3px solid #00ff9f !important;
        border-radius: 10px !important;
        padding: 18px !important;
        transition: all 0.3s ease !important;
    }

    .stMetric:hover {
        transform: translateY(-3px) !important;
        border-color: rgba(0, 255, 159, 0.3) !important;
        box-shadow: 0 8px 20px rgba(0, 255, 159, 0.15) !important;
    }

    [data-testid="stMetricValue"] {
        color: #00ff9f !important;
        font-weight: 700 !important;
    }

    /* ===== MESSAGES ===== */
    .stInfo, .stSuccess {
        background: rgba(0, 255, 159, 0.08) !important;
        border: 1px solid #00ff9f !important;
        border-radius: 10px !important;
    }

    .stError {
        background: rgba(255, 107, 107, 0.08) !important;
        border: 1px solid #ff6b6b !important;
        border-radius: 10px !important;
    }

    /* ===== DIVIDER ===== */
    hr {
        border: none !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 159, 0.15), transparent) !important;
        margin: 30px 0 !important;
    }

    /* ===== SCROLLBAR ===== */
    ::-webkit-scrollbar {
        width: 8px !important;
    }

    ::-webkit-scrollbar-track {
        background: rgba(18, 23, 31, 0.3) !important;
    }

    ::-webkit-scrollbar-thumb {
        background: rgba(0, 255, 159, 0.3) !important;
        border-radius: 10px !important;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: rgba(0, 255, 159, 0.5) !important;
    }

    /* ===== CUSTOM CARDS ===== */
    .emotion-card {
        background: linear-gradient(135deg, rgba(0, 255, 159, 0.08) 0%, rgba(0, 229, 204, 0.08) 100%) !important;
        border: 2px solid rgba(0, 255, 159, 0.2) !important;
        border-radius: 16px !important;
        padding: 40px 30px !important;
        text-align: center !important;
        animation: slide-up-fade 0.6s ease forwards, glow 2s ease infinite !important;
    }

    .stat-card {
        background: rgba(18, 23, 31, 0.4) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        transition: all 0.3s ease !important;
    }

    .stat-card:hover {
        border-color: rgba(0, 255, 159, 0.2) !important;
        transform: translateY(-2px) !important;
    }
</style>
""", unsafe_allow_html=True)


# ===== LOAD MODEL =====
@st.cache_resource
def load_predictor():
    try:
        return EmotionPredictor(
            model_path='models/cnn_model_best.h5',
            scaler_path='models/scaler.pkl',
            mapping_path='models/emotion_mapping.pkl'
        )
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()


predictor = load_predictor()

# ===== SESSION STATE =====
if 'emotions_log' not in st.session_state:
    st.session_state.emotions_log = []

# ===== HEADER =====
st.markdown("""
<div style="text-align: center; padding: 50px 0 30px 0; animation: slide-up-fade 0.8s ease;">
    <div style="font-size: 12px; letter-spacing: 2px; color: #00ff9f; margin-bottom: 15px; text-transform: uppercase; opacity: 0.8;">
        🎤 Emotion Detection Platform
    </div>
    <h1 style="font-size: 48px; margin: 0 0 15px 0; background: linear-gradient(135deg, #00ff9f 0%, #00e5cc 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        EMOTIDETECT
    </h1>
    <p style="font-size: 14px; color: rgba(224, 230, 240, 0.6); margin: 0; max-width: 600px; margin-left: auto; margin-right: auto;">
        Upload audio or record voice to detect emotions with advanced neural networks. 96.4% global accuracy.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ===== TABS =====
tab1, tab2, tab3 = st.tabs(["🎤 ANALYZE", "📊 ANALYTICS", "💬 HISTORY"])

# ===== TAB 1: ANALYZE =====
with tab1:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown("""
        <div style="animation: slide-up-fade 0.6s ease;">
            <h2 style="font-size: 20px; margin: 0 0 20px 0;">Audio Analysis</h2>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="glass-card" style="padding: 12px; margin-bottom: 15px; border-top: 2px solid #00ff9f;">
            <p style="margin: 0; font-size: 12px; color: rgba(224, 230, 240, 0.6);">
            <strong style="color: #00ff9f;">✓ FORMATS:</strong> MP3 • WAV • M4A • FLAC • OGG • WMA • AAC
            </p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "📁 Upload Audio File",
            type=['wav', 'mp3', 'm4a', 'flac', 'ogg', 'wma', 'aac'],
            key="file_upload"
        )

        if uploaded_file:
            file_size = uploaded_file.size / (1024 * 1024)
            st.markdown(f"""
            <div class="glass-card" style="padding: 12px; margin: 15px 0; border-left: 3px solid #00ff9f;">
                <p style="margin: 0; font-size: 12px; color: #00ff9f; font-weight: 600;">
                ✓ {uploaded_file.name} ({file_size:.2f}MB)
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.audio(uploaded_file)

            if st.button("🚀 ANALYZE AUDIO", use_container_width=True):
                try:
                    prog = st.progress(0)
                    status = st.empty()

                    with tempfile.NamedTemporaryFile(delete=False,
                                                     suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        tmp_path = tmp.name

                    audio, sr = librosa.load(tmp_path, sr=16000)
                    duration = len(audio) / sr
                    chunk_size = 3.0
                    n_chunks = max(1, int(np.ceil(duration / chunk_size)))

                    st.session_state.emotions_log = []

                    for i in range(n_chunks):
                        start = int(i * chunk_size * sr)
                        end = int((i + 1) * chunk_size * sr)
                        chunk = audio[start:end]

                        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tc:
                            sf.write(tc.name, chunk, sr)
                            chunk_path = tc.name

                        result = predictor.predict(chunk_path)
                        os.unlink(chunk_path)

                        if not result.get('error'):
                            st.session_state.emotions_log.append({
                                'time': f"{i * chunk_size:.1f}s",
                                'emotion': result['emotion'],
                                'confidence': result['confidence'],
                                'emoji': result['emoji'],
                                'probs': result['probabilities']
                            })

                        prog.progress((i + 1) / n_chunks)
                        status.text(f"⏳ Processing {i + 1}/{n_chunks}...")

                    os.unlink(tmp_path)
                    status.success(f"✅ Detected {len(st.session_state.emotions_log)} emotions")
                    st.rerun()

                except Exception as e:
                    st.error(f"❌ {str(e)}")

        st.markdown("---")

        st.markdown("""
        <div style="animation: slide-up-fade 0.6s ease 200ms;">
            <h2 style="font-size: 20px; margin: 0 0 20px 0;">📊 Emotion Stream</h2>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.emotions_log:
            for i, item in enumerate(st.session_state.emotions_log):
                emotion = item['emotion'].upper()
                conf = item['confidence']
                emoji = item['emoji']
                time_label = item['time']

                colors = {
                    'angry': '#ff6b6b', 'sad': '#b084cc', 'fearful': '#4b5563',
                    'disgust': '#ffa94d', 'happy': '#ffd93d', 'calm': '#74b9ff',
                    'neutral': '#a8b5c4', 'surprised': '#81ecec'
                }
                color = colors.get(item['emotion'], '#00ff9f')

                st.markdown(f"""
                <div class="glass-card glass-card-hover" style="
                    border-left: 4px solid {color};
                    padding: 12px;
                    margin-bottom: 8px;
                    animation: slide-up-fade 0.6s ease {i * 100}ms;
                ">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div style="display: flex; gap: 12px; align-items: center;">
                            <span style="font-size: 24px;">{emoji}</span>
                            <div>
                                <p style="margin: 0; font-weight: 600; font-size: 13px; color: #e0e6f0;">{emotion}</p>
                                <small style="color: rgba(224, 230, 240, 0.5); font-size: 11px;">{conf * 100:.0f}% confidence</small>
                            </div>
                        </div>
                        <small style="color: rgba(224, 230, 240, 0.4); font-size: 12px;">⏱️ {time_label}</small>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glass-card" style="
                border: 2px dashed rgba(0, 255, 159, 0.3);
                padding: 50px 20px;
                text-align: center;
                color: rgba(224, 230, 240, 0.5);
            ">
                📁 Upload audio to see emotions detected
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div style="animation: slide-up-fade 0.6s ease 200ms;">
            <h2 style="font-size: 20px; margin: 0 0 20px 0;">Detection Result</h2>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.emotions_log:
            last = st.session_state.emotions_log[-1]

            st.markdown(f"""
            <div class="emotion-card">
                <div style="font-size: 72px; margin-bottom: 15px; filter: drop-shadow(0 0 15px rgba(0,255,159,0.3));">
                    {last['emoji']}
                </div>
                <h3 style="font-size: 28px; margin: 0 0 10px 0; color: #00ff9f;">
                    {last['emotion'].upper()}
                </h3>
                <p style="font-size: 12px; color: rgba(224, 230, 240, 0.6); margin: 0 0 20px 0; font-weight: 300;">
                    Confidence Score
                </p>

                <div style="margin-bottom: 20px;">
                    <div style="font-size: 32px; color: #00ff9f; font-weight: 700; margin-bottom: 10px;">
                        {last['confidence'] * 100:.1f}%
                    </div>
                    <div style="width: 100%; background: rgba(18, 23, 31, 0.6); border-radius: 10px; height: 6px; overflow: hidden;">
                        <div style="width: {last['confidence'] * 100}%; height: 100%; background: linear-gradient(90deg, #00ff9f, #00e5cc); border-radius: 10px;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glass-card" style="padding: 50px 20px; text-align: center; min-height: 300px; display: flex; flex-direction: column; align-items: center; justify-content: center;">
                <div style="font-size: 48px; margin-bottom: 15px; opacity: 0.5;">😐</div>
                <p style="color: rgba(224, 230, 240, 0.5); font-size: 12px;">Upload to see result</p>
            </div>
            """, unsafe_allow_html=True)

# ===== TAB 2: ANALYTICS =====
with tab2:
    st.markdown("### 📊 Analytics Dashboard")

    if st.session_state.emotions_log:
        emotions = [e['emotion'] for e in st.session_state.emotions_log]
        confs = [e['confidence'] for e in st.session_state.emotions_log]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total", len(emotions))
        with col2:
            st.metric("Avg Conf", f"{np.mean(confs):.0%}")
        with col3:
            st.metric("Common", max(set(emotions), key=emotions.count).upper())
        with col4:
            st.metric("Max", f"{max(confs):.0%}")

        st.markdown("<hr>", unsafe_allow_html=True)

        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### 📈 Confidence Timeline")
            fig = go.Figure(data=[go.Scatter(
                x=list(range(len(confs))), y=confs, mode='lines+markers',
                line=dict(color='#00ff9f', width=3),
                marker=dict(size=8),
                fill='tozeroy'
            )])
            fig.update_layout(
                height=300,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e0e6f0'),
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("#### 🎲 Distribution")
            counts = {e: emotions.count(e) for e in set(emotions)}
            fig = go.Figure(data=[go.Pie(labels=list(counts.keys()), values=list(counts.values()), hole=0.3)])
            fig.update_layout(height=300, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font=dict(color='#e0e6f0'))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No analytics yet - upload audio to get started!")

# ===== TAB 3: HISTORY =====
with tab3:
    st.markdown("### 💬 Detection History")

    if st.session_state.emotions_log:
        for i, item in enumerate(st.session_state.emotions_log, 1):
            with st.expander(f"#{i} {item['emoji']} {item['emotion'].upper()} - {item['time']}"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Emotion", item['emotion'].upper())
                with col_b:
                    st.metric("Confidence", f"{item['confidence'] * 100:.0f}%")
    else:
        st.info("No history yet")

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: rgba(224, 230, 240, 0.4); font-size: 11px; padding: 30px 0;">
    <p>EMOTIDETECT © 2026 • Emotion Detection AI</p>
</div>
""", unsafe_allow_html=True)