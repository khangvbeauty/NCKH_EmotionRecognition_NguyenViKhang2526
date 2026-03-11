#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""🔬 EmotiDetect Research Edition v3.0
Features:
  - Session Management + Subject Metadata
  - Emotion Timeline Chart (SVG, clickable)
  - Playback per chunk (live recording)
  - Manual Annotation Mode
  - Confidence Threshold Slider
  - Export CSV (SPSS/R/Python ready)
  - HTML Report (print to PDF)
  - Inter-session Comparison
  - Live Recording + Realtime Detection
"""

import sys, os, io, csv, json, uuid
from datetime import datetime
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from flask import Flask, jsonify, request, send_from_directory, render_template_string, make_response
from flask_cors import CORS
import tempfile, librosa, soundfile as sf
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
try:
    from emotion_predictor import EmotionPredictor
except:
    print("emotion_predictor.py not found"); sys.exit(1)

app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

try:
    predictor = EmotionPredictor(
        model_path='models/cnn_model_best.h5',
        scaler_path='models/scaler.pkl',
        mapping_path='models/emotion_mapping.pkl'
    )
    print("Model loaded OK")
except Exception as e:
    print(f"Model error: {e}"); sys.exit(1)

# File-backed persistent session store
DATA_FILE = Path(__file__).parent / 'data' / 'sessions.json'

def _load_sessions():
    try:
        DATA_FILE.parent.mkdir(exist_ok=True)
        if DATA_FILE.exists():
            with open(DATA_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
    except:
        pass
    return {}

def _save_sessions():
    try:
        DATA_FILE.parent.mkdir(exist_ok=True)
        with open(DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Warning: could not save sessions: {e}")

sessions = _load_sessions()
print(f"Loaded {len(sessions)} existing sessions from disk")

# =============================================================
# HTML TEMPLATE (single-file, no external CSS build needed)
# =============================================================
HTML = r'''<!DOCTYPE html>
<html lang="en" class="scroll-smooth">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EmotiDetect Research v3</title>
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://code.iconify.design/iconify-icon/1.0.7/iconify-icon.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
body{font-family:'Inter',sans-serif}
@keyframes grad{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
@keyframes sup{0%{opacity:0;transform:translateY(14px)}100%{opacity:1;transform:translateY(0)}}
@keyframes psoft{0%,100%{transform:scale(1)}50%{transform:scale(1.03)}}
@keyframes spin{to{transform:rotate(360deg)}}
.ag{animation:grad 4s ease infinite;background-size:200% 200%}
.as{animation:sup .5s cubic-bezier(.16,1,.3,1) both}
.aps{animation:psoft 2s infinite}
.aspin{animation:spin .7s linear infinite}
.d1{animation-delay:.1s}.d2{animation-delay:.2s}.d3{animation-delay:.3s}
.glass{background:rgba(18,23,31,.35);backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.06)}
.gh{transition:all .3s}
.gh:hover{background:rgba(18,23,31,.55);border-color:rgba(0,255,159,.22);transform:translateY(-2px);box-shadow:0 12px 30px -8px rgba(0,0,0,.5)}
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:#0a0e18}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,.1);border-radius:10px}
input[type=file]{display:none}
.dov{border-color:rgba(0,255,159,.6)!important;background:rgba(0,255,159,.04)}
.modal-bg{position:fixed;inset:0;background:rgba(0,0,0,.75);backdrop-filter:blur(5px);z-index:200;display:flex;align-items:center;justify-content:center}
input[type=range]{-webkit-appearance:none;height:3px;border-radius:2px;background:rgba(255,255,255,.1);outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;background:#00ff9f;cursor:pointer}
.tab-on{background:rgba(0,255,159,.1);color:#00ff9f;border-color:rgba(0,255,159,.3)}
.ann-row{border-left:2px solid #f59e0b}
</style>
</head>
<body class="bg-[#0a0e18] text-[#e0e6f0] antialiased flex overflow-x-hidden">

<!-- SIDEBAR -->
<nav class="w-56 flex-shrink-0 glass border-r border-white/5 sticky top-0 h-screen flex flex-col z-50">
  <div class="p-5 flex items-center gap-2 border-b border-white/5">
    <iconify-icon icon="solar:soundwave-linear" class="text-[#00ff9f] text-xl"></iconify-icon>
    <span class="font-semibold text-white text-sm tracking-tight">EMOTI<span class="text-[#00ff9f] font-normal">DETECT</span></span>
    <span class="ml-auto text-[9px] text-[#00ff9f] border border-[#00ff9f]/30 px-1.5 py-0.5 rounded-full">R&amp;D</span>
  </div>
  <div class="flex flex-col gap-0.5 p-3 flex-grow text-sm">
    <a href="#dash" class="flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-white/50 hover:text-white hover:bg-white/5 transition-colors"><iconify-icon icon="solar:home-2-linear"></iconify-icon>Dashboard</a>
    <a href="#analyze" class="flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-white/50 hover:text-white hover:bg-white/5 transition-colors"><iconify-icon icon="solar:waveform-linear"></iconify-icon>Analyze</a>
    <a href="#sessions" class="flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-white/50 hover:text-white hover:bg-white/5 transition-colors"><iconify-icon icon="solar:folder-with-files-linear"></iconify-icon>Sessions</a>
    <a href="#compare" class="flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-white/50 hover:text-white hover:bg-white/5 transition-colors"><iconify-icon icon="solar:chart-2-linear"></iconify-icon>Compare</a>
    <a href="#analytics" class="flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-white/50 hover:text-white hover:bg-white/5 transition-colors"><iconify-icon icon="solar:pie-chart-2-linear"></iconify-icon>Analytics</a>
  </div>
  <div class="p-3 border-t border-white/5">
    <div id="sideSession" class="px-3 py-2 rounded-lg bg-white/3 text-[11px] text-white/30">No active session</div>
  </div>
</nav>

<!-- MAIN -->
<main class="flex-grow flex flex-col p-5 lg:p-9 gap-12 max-w-5xl">

  <!-- DASHBOARD -->
  <section id="dash" class="as pt-3 flex flex-col gap-5">
    <div>
      <span class="inline-flex items-center gap-1.5 text-xs text-[#00ff9f] border border-[#00ff9f]/30 bg-[#00ff9f]/5 px-3 py-1 rounded-full mb-4">
        <span class="w-1.5 h-1.5 rounded-full bg-[#00ff9f] animate-pulse"></span>Research Edition v3.0
      </span>
      <h1 class="text-4xl font-medium tracking-tight leading-tight mb-2">Speech Emotion Recognition<br>
        <span class="text-transparent bg-clip-text bg-gradient-to-r from-[#00ff9f] via-[#00e5cc] to-[#00ff9f] ag">Research Platform</span>
      </h1>
      <p class="text-sm text-white/30 max-w-md">Structured data collection, annotation, timeline analysis, and multi-session comparison for scientific research.</p>
    </div>
    <div class="grid grid-cols-2 md:grid-cols-4 gap-3">
      <div class="glass p-4 rounded-xl"><p class="text-white/30 text-xs mb-1">Sessions</p><p class="text-2xl font-medium" id="st-s">0</p></div>
      <div class="glass p-4 rounded-xl"><p class="text-white/30 text-xs mb-1">Detections</p><p class="text-2xl font-medium text-[#00ff9f]" id="st-d">0</p></div>
      <div class="glass p-4 rounded-xl"><p class="text-white/30 text-xs mb-1">Avg Conf</p><p class="text-2xl font-medium" id="st-c">--%</p></div>
      <div class="glass p-4 rounded-xl"><p class="text-white/30 text-xs mb-1">Subjects</p><p class="text-2xl font-medium text-[#00ff9f]" id="st-sb">0</p></div>
    </div>
  </section>

  <!-- ANALYZE -->
  <section id="analyze" class="as d1 flex flex-col gap-4">
    <div class="flex items-center justify-between">
      <h2 class="text-lg font-medium">Audio Analysis</h2>
      <span class="text-xs text-white/30" id="status-text">Ready</span>
    </div>

    <!-- STEP 1: Subject metadata -->
    <div class="glass rounded-xl p-5 border border-white/5">
      <div class="flex items-center gap-2 mb-3">
        <span class="w-5 h-5 rounded-full bg-[#00ff9f] text-[#0a0e18] text-[10px] font-bold flex items-center justify-center">1</span>
        <span class="text-sm font-medium">Session Metadata</span>
        <span class="text-xs text-white/30 ml-1">— required for research data integrity</span>
      </div>
      <div class="grid grid-cols-2 md:grid-cols-4 gap-3 mb-3">
        <div><label class="text-[10px] text-white/30 block mb-1">Subject ID *</label>
          <input id="m-sid" placeholder="S001" class="w-full glass rounded-lg px-3 py-2 text-sm bg-transparent border border-white/10 outline-none focus:border-[#00ff9f]/50 text-white"></div>
        <div><label class="text-[10px] text-white/30 block mb-1">Age</label>
          <input id="m-age" type="number" placeholder="22" class="w-full glass rounded-lg px-3 py-2 text-sm bg-transparent border border-white/10 outline-none focus:border-[#00ff9f]/50 text-white"></div>
        <div><label class="text-[10px] text-white/30 block mb-1">Gender</label>
          <select id="m-gender" class="w-full glass rounded-lg px-3 py-2 text-sm bg-[#12171f] border border-white/10 outline-none text-white">
            <option value="">--</option><option>Male</option><option>Female</option><option>Other</option>
          </select></div>
        <div><label class="text-[10px] text-white/30 block mb-1">Condition</label>
          <select id="m-cond" class="w-full glass rounded-lg px-3 py-2 text-sm bg-[#12171f] border border-white/10 outline-none text-white">
            <option value="clean">Clean</option><option value="noisy">Noisy</option>
            <option value="phone">Phone call</option><option value="outdoor">Outdoor</option>
          </select></div>
      </div>
      <div class="flex gap-3">
        <input id="m-notes" placeholder="Notes (language, accent, scenario...)" class="flex-grow glass rounded-lg px-3 py-2 text-sm bg-transparent border border-white/10 outline-none focus:border-[#00ff9f]/50 text-white">
        <button onclick="startSession()" class="px-5 py-2 bg-[#00ff9f] text-[#0a0e18] rounded-lg text-sm font-medium hover:bg-[#00ff9f]/90 transition-colors flex items-center gap-2 whitespace-nowrap">
          <iconify-icon icon="solar:play-bold"></iconify-icon>Start Session
        </button>
      </div>
      <div id="sessionBadge" class="hidden mt-3 text-xs text-[#00ff9f] flex items-center gap-2">
        <iconify-icon icon="solar:check-circle-bold"></iconify-icon>
        <span id="sessionBadgeTxt"></span>
        <button onclick="endSession()" class="ml-2 text-white/30 hover:text-white underline">End</button>
      </div>
    </div>

    <!-- STEP 2: Input + Threshold + Tabs -->
    <div class="glass rounded-xl p-5 border border-white/5">
      <div class="flex items-center gap-2 mb-3">
        <span class="w-5 h-5 rounded-full bg-[#00e5cc] text-[#0a0e18] text-[10px] font-bold flex items-center justify-center">2</span>
        <span class="text-sm font-medium">Input Audio</span>
        <!-- Threshold slider -->
        <div class="ml-auto flex items-center gap-2">
          <span class="text-xs text-white/30">Min conf:</span>
          <input type="range" id="slider" min="0" max="100" value="0" class="w-20" oninput="setThreshold(+this.value)">
          <span class="text-xs text-[#00ff9f] w-8" id="sliderVal">0%</span>
        </div>
      </div>
      <!-- Tabs -->
      <div class="flex gap-2 mb-4">
        <button id="tUp" onclick="switchTab('up')" class="tab-on flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/10 text-xs transition-all"><iconify-icon icon="solar:cloud-upload-linear"></iconify-icon>Upload</button>
        <button id="tRec" onclick="switchTab('rec')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/10 text-xs text-white/40 hover:text-white transition-all"><iconify-icon icon="solar:microphone-2-linear" class="text-[#00e5cc]"></iconify-icon>Live Record</button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-5 gap-4">
        <!-- Left -->
        <div class="lg:col-span-3 flex flex-col gap-3">

          <!-- Upload panel -->
          <div id="pUp">
            <label id="dropZone" class="glass border-2 border-dashed border-white/10 hover:border-[#00ff9f]/40 rounded-xl p-8 flex flex-col items-center gap-3 cursor-pointer h-48 relative overflow-hidden group transition-colors"
              ondragover="ev.preventDefault();this.classList.add('dov')" ondragleave="this.classList.remove('dov')"
              ondrop="ev.preventDefault();this.classList.remove('dov');handleDrop(ev)">
              <div class="w-11 h-11 rounded-full bg-[#12171f] border border-white/5 flex items-center justify-center group-hover:scale-110 transition-transform z-10">
                <iconify-icon icon="solar:cloud-upload-linear" class="text-2xl text-[#00e5cc]"></iconify-icon>
              </div>
              <div class="text-center z-10">
                <p class="text-sm font-medium text-white mb-1" id="dropTxt">Click to upload or drag &amp; drop</p>
                <p class="text-xs text-white/30">MP3 WAV M4A FLAC OGG (Max 50MB)</p>
              </div>
              <input type="file" id="fInput" accept="audio/*" onchange="loadFile(this.files[0])">
            </label>
            <div id="audioBar" class="hidden glass rounded-xl p-3 flex items-center gap-3 mt-2">
              <button onclick="togglePlay()" class="w-8 h-8 rounded-full bg-[#00ff9f]/10 text-[#00ff9f] flex items-center justify-center hover:bg-[#00ff9f]/20 flex-shrink-0">
                <iconify-icon icon="solar:play-linear" class="text-base ml-0.5" id="playIco"></iconify-icon>
              </button>
              <div class="flex-grow flex flex-col gap-1">
                <div class="flex justify-between text-xs">
                  <span class="text-white truncate max-w-[170px]" id="fName">--</span>
                  <span class="text-white/30" id="fDur">0:00</span>
                </div>
                <div class="w-full bg-[#0a0e18] rounded-full h-1 cursor-pointer" onclick="seekAudio(event)">
                  <div class="bg-gradient-to-r from-[#00e5cc] to-[#00ff9f] h-full rounded-full transition-all" id="fProg" style="width:0%"></div>
                </div>
              </div>
            </div>
            <audio id="audioEl" class="hidden"></audio>
          </div>

          <!-- Record panel -->
          <div id="pRec" class="hidden flex flex-col gap-2">
            <div class="glass rounded-xl h-48 flex flex-col items-center justify-center relative overflow-hidden">
              <canvas id="waveC" class="absolute inset-0 w-full h-full opacity-80"></canvas>
              <div id="rIdle" class="z-10 flex flex-col items-center gap-2">
                <div class="w-12 h-12 rounded-full bg-[#12171f] border border-white/5 flex items-center justify-center">
                  <iconify-icon icon="solar:microphone-2-linear" class="text-2xl text-white/20"></iconify-icon>
                </div>
                <p class="text-xs text-white/30">Press Record to start live detection</p>
              </div>
              <div id="rActive" class="hidden z-10 flex flex-col items-center gap-2">
                <div class="w-12 h-12 rounded-full bg-red-500/10 border-2 border-red-400/50 flex items-center justify-center animate-pulse">
                  <iconify-icon icon="solar:microphone-2-bold" class="text-2xl text-red-400"></iconify-icon>
                </div>
                <div class="flex items-center gap-2 text-xs">
                  <span class="w-2 h-2 rounded-full bg-red-500 animate-pulse"></span>
                  <span class="text-white font-medium">Recording</span>
                  <span class="text-white/40" id="rTimer">0s</span>
                </div>
                <p class="text-[10px] text-white/30">Auto-detecting every 3s</p>
              </div>
            </div>
            <div class="flex gap-2">
              <button id="bRec" onclick="startRec()" class="flex-1 flex items-center justify-center gap-2 py-2.5 bg-red-500/10 border border-red-500/30 text-red-400 hover:bg-red-500/20 rounded-xl text-xs font-medium transition-all">
                <iconify-icon icon="solar:microphone-2-linear"></iconify-icon>Start Recording
              </button>
              <button id="bStop" onclick="stopRec()" class="hidden flex-1 flex items-center justify-center gap-2 py-2.5 glass border border-white/10 text-white/50 hover:bg-white/5 rounded-xl text-xs font-medium transition-all">
                <iconify-icon icon="solar:stop-linear"></iconify-icon>Stop
              </button>
            </div>
          </div>

          <!-- Streams -->
          <div id="uploadStream" class="hidden flex flex-col gap-1.5">
            <p class="text-[10px] text-white/30">Detected segments:</p>
            <div id="uploadItems" class="flex flex-col gap-1.5 max-h-36 overflow-y-auto pr-1"></div>
          </div>
          <div id="liveStream" class="hidden flex flex-col gap-1.5">
            <p class="text-[10px] text-white/30">Live segments:</p>
            <div id="liveItems" class="flex flex-col gap-1.5 max-h-36 overflow-y-auto pr-1"></div>
          </div>

          <!-- Analyze button -->
          <div class="flex justify-end gap-2 mt-1">
            <div id="loadDiv" class="hidden flex items-center gap-2 text-xs text-white/40">
              <div class="w-3 h-3 border-2 border-[#00ff9f] border-t-transparent rounded-full aspin"></div>Analyzing...
            </div>
            <button id="analyzeBtn" onclick="analyze()" class="hidden px-5 py-2 bg-white text-[#0a0e18] rounded-lg text-xs font-medium hover:bg-white/90 transition-colors flex items-center gap-1.5">
              Analyze Audio <iconify-icon icon="solar:magic-stick-3-linear"></iconify-icon>
            </button>
          </div>
        </div>

        <!-- Result card -->
        <div class="lg:col-span-2">
          <div class="glass rounded-2xl p-6 flex flex-col items-center text-center relative overflow-hidden group min-h-64">
            <div class="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-40 h-40 bg-[#00ff9f]/10 rounded-full blur-[50px] pointer-events-none"></div>
            <div class="text-6xl mb-4 z-10 aps" id="rEmoji">🎯</div>
            <h3 class="text-xl font-medium uppercase mb-1 z-10" id="rLabel">Waiting...</h3>
            <p class="text-xs text-white/30 mb-5 max-w-[180px] z-10" id="rDesc">Start a session and upload audio</p>
            <div class="w-full max-w-[200px] z-10">
              <div class="flex justify-between text-xs mb-1">
                <span class="text-white/30">Confidence</span>
                <span class="text-[#00ff9f] font-medium" id="rConf">--%</span>
              </div>
              <div class="w-full bg-[#0a0e18] rounded-full h-1 overflow-hidden">
                <div class="bg-gradient-to-r from-[#00ff9f] to-[#00e5cc] h-full rounded-full transition-all duration-700" id="rBar" style="width:0%"></div>
              </div>
            </div>
            <p id="latency" class="hidden mt-3 text-[10px] text-white/20 z-10">Latency: <span id="latMs">--</span>ms</p>
          </div>
        </div>
      </div>
    </div>

    <!-- STEP 3: Timeline -->
    <div id="tlCard" class="hidden glass rounded-xl p-5 border border-white/5">
      <div class="flex items-center justify-between mb-4">
        <div class="flex items-center gap-2">
          <span class="w-5 h-5 rounded-full bg-purple-500 text-white text-[10px] font-bold flex items-center justify-center">3</span>
          <span class="text-sm font-medium">Emotion Timeline</span>
          <span class="text-xs text-white/30" id="tlLabel"></span>
        </div>
        <div class="flex gap-2">
          <button onclick="doExportCSV()" class="flex items-center gap-1.5 px-3 py-1.5 glass border border-white/10 hover:bg-white/5 text-xs text-white/60 rounded-lg transition-colors">
            <iconify-icon icon="solar:download-linear"></iconify-icon>CSV
          </button>
          <a id="reportLink" href="#" target="_blank" class="flex items-center gap-1.5 px-3 py-1.5 glass border border-white/10 hover:bg-white/5 text-xs text-white/60 rounded-lg transition-colors">
            <iconify-icon icon="solar:file-text-linear"></iconify-icon>Report
          </a>
        </div>
      </div>
      <div id="tlWrap" class="overflow-x-auto"></div>
      <div id="tlLegend" class="flex flex-wrap gap-x-4 gap-y-1 mt-3"></div>
      <p class="text-[10px] text-white/20 mt-2">Click any segment to annotate or play back (live recordings)</p>
    </div>
  </section>

  <!-- SESSIONS -->
  <section id="sessions" class="as d2 flex flex-col gap-4">
    <div class="flex items-center justify-between">
      <h2 class="text-lg font-medium">Session Library</h2>
      <div class="flex gap-2">
        <button onclick="loadSessions()" class="flex items-center gap-1.5 px-3 py-1.5 glass border border-white/10 hover:bg-white/5 text-xs text-white/50 rounded-lg transition-colors"><iconify-icon icon="solar:refresh-linear"></iconify-icon>Refresh</button>
        <button onclick="clearAllSessions()" class="flex items-center gap-1.5 px-3 py-1.5 glass border border-red-500/30 hover:bg-red-500/10 text-xs text-red-400 rounded-lg transition-colors"><iconify-icon icon="solar:trash-bin-trash-linear"></iconify-icon>Clear All</button>
      </div>
    </div>
    <div id="sessList" class="flex flex-col gap-2">
      <p class="text-white/20 text-sm text-center py-8">No sessions yet.</p>
    </div>
  </section>

  <!-- COMPARE -->
  <section id="compare" class="as d2 flex flex-col gap-4">
    <h2 class="text-lg font-medium">Inter-session Comparison</h2>
    <div class="glass rounded-xl p-5">
      <div class="flex flex-wrap gap-3 mb-5">
        <div class="flex-1 min-w-[160px]">
          <label class="text-[10px] text-white/30 block mb-1">Session A</label>
          <select id="cmpA" class="w-full glass rounded-lg px-3 py-2 text-sm bg-[#12171f] border border-white/10 outline-none text-white">
            <option value="">-- select --</option></select></div>
        <div class="flex-1 min-w-[160px]">
          <label class="text-[10px] text-white/30 block mb-1">Session B</label>
          <select id="cmpB" class="w-full glass rounded-lg px-3 py-2 text-sm bg-[#12171f] border border-white/10 outline-none text-white">
            <option value="">-- select --</option></select></div>
        <div class="flex items-end">
          <button onclick="runCompare()" class="px-5 py-2 bg-[#00ff9f] text-[#0a0e18] rounded-lg text-sm font-medium hover:bg-[#00ff9f]/90 transition-colors">Compare</button>
        </div>
      </div>
      <div id="cmpResult" class="text-white/20 text-sm text-center py-4">Select two sessions above.</div>
    </div>
  </section>

  <!-- ANALYTICS -->
  <section id="analytics" class="as d3 flex flex-col gap-4 mb-16">
    <h2 class="text-lg font-medium">Global Analytics</h2>
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
      <div class="glass rounded-xl p-5 border-t-2 border-t-[#00ff9f]">
        <p class="text-xs text-white/30 mb-3">Most Common Emotion</p>
        <div class="flex items-center gap-3">
          <span class="text-4xl" id="an-em">🤔</span>
          <div><p class="text-base font-medium" id="an-name">--</p><p class="text-[10px] text-white/30" id="an-pct">No data</p></div>
        </div>
      </div>
      <div class="glass rounded-xl p-5">
        <p class="text-xs text-white/30 mb-3">Confidence Histogram</p>
        <div id="an-hist" class="flex items-end gap-1 h-14"></div>
      </div>
    </div>
    <div class="glass rounded-xl p-5">
      <p class="text-sm font-medium mb-4">Emotion Distribution (all sessions)</p>
      <div id="an-dist" class="flex flex-col gap-2"><p class="text-white/20 text-xs">No data yet.</p></div>
    </div>
  </section>
</main>

<!-- ANNOTATION MODAL -->
<div id="annModal" class="hidden modal-bg" onclick="if(event.target===this)this.classList.add('hidden')">
  <div class="glass rounded-2xl p-6 w-80 border border-white/10">
    <h3 class="text-sm font-medium mb-1">Manual Annotation</h3>
    <p class="text-xs text-white/30 mb-3" id="annInfo">Segment at --</p>
    <p class="text-xs text-white/50 mb-2">Model: <span id="annPred" class="text-white font-medium"></span></p>
    <p class="text-xs text-white/40 mb-2">Correct label:</p>
    <div class="grid grid-cols-4 gap-1.5 mb-3" id="annBtns"></div>
    <div class="flex items-center gap-2 mb-3">
      <input type="checkbox" id="annFlag" class="accent-amber-400">
      <label class="text-xs text-white/40">Flag as uncertain</label>
    </div>
    <!-- Chunk playback (live only) -->
    <div id="annPlayWrap" class="hidden glass rounded-xl p-2.5 flex items-center gap-2 mb-3">
      <button onclick="toggleAnnPlay()" class="w-7 h-7 rounded-full bg-[#00ff9f]/10 text-[#00ff9f] flex items-center justify-center hover:bg-[#00ff9f]/20">
        <iconify-icon icon="solar:play-linear" class="text-sm ml-0.5" id="annPlayIco"></iconify-icon>
      </button>
      <div class="flex-col flex-grow gap-1">
        <p class="text-[10px] text-white/30 mb-0.5">Listen to this segment</p>
        <div class="w-full bg-[#0a0e18] rounded-full h-0.5">
          <div class="bg-[#00ff9f] h-full rounded-full" id="annPlayProg" style="width:0%"></div>
        </div>
      </div>
    </div>
    <audio id="annAudio" class="hidden"></audio>
    <div class="flex gap-2">
      <button onclick="saveAnnotation()" class="flex-1 py-2 bg-[#00ff9f] text-[#0a0e18] rounded-lg text-xs font-medium">Save</button>
      <button onclick="document.getElementById('annModal').classList.add('hidden')" class="flex-1 py-2 glass border border-white/10 text-white/40 hover:bg-white/5 rounded-lg text-xs">Cancel</button>
    </div>
  </div>
</div>

<script>
// ──────────────────────────────────────────────────────────────
// DATA
// ──────────────────────────────────────────────────────────────
const EMO  = ['angry','calm','disgust','fearful','happy','neutral','sad','surprised'];
const EMOJ = {angry:'😠',calm:'😌',disgust:'😒',fearful:'😨',happy:'😊',neutral:'😐',sad:'😢',surprised:'😲'};
const COL  = {angry:'#ef4444',calm:'#3b82f6',disgust:'#f97316',fearful:'#6b7280',happy:'#00ff9f',neutral:'#94a3b8',sad:'#8b5cf6',surprised:'#f59e0b'};
const DES  = {angry:'High energy, short pitch bursts.',calm:'Low arousal, steady vocal tone.',disgust:'Negative inflection, low pitch.',fearful:'Irregular breath, pitch spikes.',happy:'Positive modulation, pitch variance.',neutral:'Steady tone, minimal markers.',sad:'Low energy, slow speech rate.',surprised:'Sudden pitch rise, energy spike.'};

// App state
const S = {
  sid: null,          // current session id
  file: null,         // uploaded file
  threshold: 0,       // min confidence filter (%)
  blobs: {},          // {sid: {idx: blobURL}} for live chunk playback
  annSid: null, annIdx: null,  // annotation targets
  // Live recording
  stream: null, isRec: false,
  recInt: null, timerInt: null, recSec: 0,
  ctx: null, analyser: null, waveId: null,
  selLabel: null,     // selected annotation label
};

// ──────────────────────────────────────────────────────────────
// SESSION
// ──────────────────────────────────────────────────────────────
async function startSession() {
  const sid = document.getElementById('m-sid').value.trim();
  if (!sid) { alert('Subject ID required!'); document.getElementById('m-sid').focus(); return; }
  const meta = { subject_id:sid, age:document.getElementById('m-age').value||null,
    gender:document.getElementById('m-gender').value||null,
    condition:document.getElementById('m-cond').value,
    notes:document.getElementById('m-notes').value||null };
  const r = await fetch('/api/sessions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(meta)});
  const d = await r.json();
  S.sid = d.session_id;
  document.getElementById('sessionBadge').classList.remove('hidden');
  document.getElementById('sessionBadgeTxt').textContent = `Session ${d.session_id.slice(0,8)} — ${sid} | ${meta.condition}`;
  document.getElementById('sideSession').innerHTML = `<span class="text-[#00ff9f] font-medium">${sid}</span><br><span class="text-white/20">${meta.condition}</span>`;
  document.getElementById('status-text').textContent = 'Session active';
  document.getElementById('reportLink').href = `/api/sessions/${S.sid}/report`;
  refreshStats();
}
async function endSession() {
  S.sid = null;
  document.getElementById('sessionBadge').classList.add('hidden');
  document.getElementById('sideSession').textContent = 'No active session';
  await loadSessions(); refreshStats();
}

// ──────────────────────────────────────────────────────────────
// FILE / AUDIO PLAYER
// ──────────────────────────────────────────────────────────────
function handleDrop(ev) {
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith('audio/')) loadFile(f);
}
function loadFile(f) {
  S.file = f;
  document.getElementById('dropTxt').textContent = '✅ ' + f.name;
  document.getElementById('fName').textContent = f.name;
  const a = document.getElementById('audioEl');
  a.src = URL.createObjectURL(f);
  a.onloadedmetadata = () => {
    const m=Math.floor(a.duration/60), s=Math.floor(a.duration%60);
    document.getElementById('fDur').textContent = `${m}:${String(s).padStart(2,'0')}`;
  };
  a.ontimeupdate = () => document.getElementById('fProg').style.width = (a.currentTime/a.duration*100)+'%';
  a.onended = () => document.getElementById('playIco').setAttribute('icon','solar:play-linear');
  document.getElementById('audioBar').classList.remove('hidden');
  document.getElementById('analyzeBtn').classList.remove('hidden');
  document.getElementById('uploadStream').classList.add('hidden');
  document.getElementById('uploadItems').innerHTML = '';
}
function togglePlay() {
  const a=document.getElementById('audioEl'), ic=document.getElementById('playIco');
  a.paused ? (a.play(), ic.setAttribute('icon','solar:pause-linear'))
           : (a.pause(), ic.setAttribute('icon','solar:play-linear'));
}
function seekAudio(ev) {
  const a=document.getElementById('audioEl');
  a.currentTime = (ev.offsetX/ev.currentTarget.offsetWidth)*a.duration;
}

// ──────────────────────────────────────────────────────────────
// UPLOAD ANALYZE
// ──────────────────────────────────────────────────────────────
// ── CLIENT-SIDE AUDIO SLICER (for upload chunk playback) ────────────
async function sliceAudioChunks(file, chunkSec = 3.0) {
  try {
    const arrayBuf = await file.arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ctx.decodeAudioData(arrayBuf);
    await ctx.close();
    const sr = decoded.sampleRate, total = decoded.duration;
    const n = Math.max(1, Math.ceil(total / chunkSec));
    const blobUrls = [];
    for (let i = 0; i < n; i++) {
      const start = i * chunkSec;
      const end = Math.min((i + 1) * chunkSec, total);
      const lenSamples = Math.floor((end - start) * sr);
      if (lenSamples <= 0) continue;
      const offline = new OfflineAudioContext(decoded.numberOfChannels, lenSamples, sr);
      const sliceBuf = offline.createBuffer(decoded.numberOfChannels, lenSamples, sr);
      for (let c = 0; c < decoded.numberOfChannels; c++) {
        const full = decoded.getChannelData(c);
        sliceBuf.copyToChannel(full.slice(Math.floor(start * sr), Math.floor(end * sr)), c);
      }
      const src = offline.createBufferSource();
      src.buffer = sliceBuf;
      src.connect(offline.destination);
      src.start();
      const rendered = await offline.startRendering();
      blobUrls.push(URL.createObjectURL(audioBufToWav(rendered)));
    }
    return blobUrls;
  } catch(e) {
    console.warn('Audio slice failed:', e.message);
    return [];
  }
}

function audioBufToWav(buf) {
  const numCh = buf.numberOfChannels, sr = buf.sampleRate, n = buf.length;
  const ab = new ArrayBuffer(44 + n * numCh * 2);
  const dv = new DataView(ab);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o+i, s.charCodeAt(i)); };
  ws(0,'RIFF'); dv.setUint32(4, 36+n*numCh*2, true);
  ws(8,'WAVE'); ws(12,'fmt ');
  dv.setUint32(16,16,true); dv.setUint16(20,1,true); dv.setUint16(22,numCh,true);
  dv.setUint32(24,sr,true); dv.setUint32(28,sr*numCh*2,true);
  dv.setUint16(32,numCh*2,true); dv.setUint16(34,16,true);
  ws(36,'data'); dv.setUint32(40,n*numCh*2,true);
  let off = 44;
  for (let i = 0; i < n; i++)
    for (let c = 0; c < numCh; c++) {
      const s = Math.max(-1, Math.min(1, buf.getChannelData(c)[i]));
      dv.setInt16(off, s < 0 ? s*0x8000 : s*0x7FFF, true); off += 2;
    }
  return new Blob([ab], {type:'audio/wav'});
}

async function analyze() {
  if (!S.file) return;
  if (!S.sid) { alert('Start a session first (fill Subject ID above)!'); return; }
  const fd = new FormData();
  fd.append('file', S.file);
  fd.append('session_id', S.sid);
  document.getElementById('loadDiv').classList.remove('hidden');
  document.getElementById('analyzeBtn').classList.add('hidden');
  document.getElementById('status-text').textContent = 'Analyzing...';
  const t0 = Date.now();
  try {
    // Detect + slice audio in parallel for speed
    const [res, chunkUrls] = await Promise.all([
      fetch('/api/detect', {method:'POST', body:fd}),
      sliceAudioChunks(S.file, 3.0)
    ]);
    const d = await res.json();
    const lat = Date.now() - t0;
    document.getElementById('loadDiv').classList.add('hidden');
    document.getElementById('analyzeBtn').classList.remove('hidden');
    if (d.status === 'success' && d.emotions.length > 0) {
      // Store blob URLs so chunk rows can play them back
      if (!S.blobs[S.sid]) S.blobs[S.sid] = {};
      chunkUrls.forEach((url, i) => { S.blobs[S.sid][i] = url; });
      showResults(d.emotions, S.sid, lat);
    } else {
      showErr(d.message || 'Error');
    }
  } catch(e) {
    document.getElementById('loadDiv').classList.add('hidden');
    document.getElementById('analyzeBtn').classList.remove('hidden');
    showErr(e.message);
  }
}

function showResults(emotions, sid, lat) {
  const vis = emotions.filter(e=>Math.round(e.confidence*100)>=S.threshold);
  const main = vis.length ? vis[vis.length-1] : emotions[emotions.length-1];
  const c = Math.round(main.confidence*100);
  document.getElementById('rEmoji').textContent = main.emoji;
  document.getElementById('rLabel').textContent = main.emotion.toUpperCase();
  document.getElementById('rConf').textContent = c+'%';
  document.getElementById('rBar').style.width = c+'%';
  document.getElementById('rDesc').textContent = DES[main.emotion]||'';
  document.getElementById('status-text').textContent = 'Done';
  document.getElementById('latency').classList.remove('hidden');
  document.getElementById('latMs').textContent = lat;

  if (emotions.length > 1) {
    document.getElementById('uploadStream').classList.remove('hidden');
    const cont = document.getElementById('uploadItems');
    cont.innerHTML = '';
    emotions.forEach((e,i) => cont.appendChild(makeChunkRow(e, i, sid, S.blobs[sid]?.[i] || null)));
  }
  renderTimeline(emotions, sid);
  refreshStats();
  updateAnalytics(emotions);
}

// ──────────────────────────────────────────────────────────────
// CHUNK ROW
// ──────────────────────────────────────────────────────────────
function makeChunkRow(e, idx, sid, blobUrl) {
  const conf = Math.round(e.confidence*100);
  const label = e.manual_label || e.emotion;
  const flagged = conf < S.threshold;
  const annotated = e.manual_label && e.manual_label !== e.emotion;
  const d = document.createElement('div');
  d.id = `cr-${sid}-${idx}`;
  d.className = `glass rounded-lg p-2.5 flex items-center justify-between gap-3 ${annotated?'ann-row':''} ${flagged?'opacity-40':''}`;
  d.innerHTML = `
    <div class="flex items-center gap-2">
      <span class="text-base">${EMOJ[label]||'❓'}</span>
      <div>
        <span class="text-xs font-medium text-white">${label.toUpperCase()}</span>
        ${annotated?'<span class="ml-1 text-[9px] text-amber-400 border border-amber-400/30 px-1 rounded">✎ edited</span>':''}
        ${flagged?'<span class="ml-1 text-[9px] text-white/30 border border-white/15 px-1 rounded">uncertain</span>':''}
        <p class="text-[10px] text-white/30">at ${e.time} · ${conf}%</p>
      </div>
    </div>
    <div class="flex items-center gap-1">
      ${blobUrl?`<button onclick="playBlob('${blobUrl}','ann-${sid}-${idx}')" class="w-6 h-6 rounded-full bg-[#00ff9f]/10 text-[#00ff9f] hover:bg-[#00ff9f]/20 flex items-center justify-center"><iconify-icon icon="solar:play-linear" class="text-xs ml-0.5" id="pico-${sid}-${idx}"></iconify-icon></button>`:''}
      <button onclick="openAnn('${sid}',${idx})" class="w-6 h-6 rounded bg-white/5 text-white/30 hover:text-amber-400 flex items-center justify-center">
        <iconify-icon icon="solar:pen-2-linear" class="text-xs"></iconify-icon>
      </button>
    </div>`;
  return d;
}

function playBlob(url, audioId) {
  let a = document.getElementById(audioId);
  if (!a) { a = document.createElement('audio'); a.id=audioId; a.className='hidden'; document.body.appendChild(a); }
  if (!a.src) a.src = url;
  a.paused ? a.play() : a.pause();
}

// ──────────────────────────────────────────────────────────────
// TIMELINE
// ──────────────────────────────────────────────────────────────
function renderTimeline(emotions, sid) {
  document.getElementById('tlCard').classList.remove('hidden');
  document.getElementById('tlLabel').textContent = sid ? `— ${sid.slice(0,8)}` : '';
  document.getElementById('reportLink').href = `/api/sessions/${sid}/report`;

  const wrap = document.getElementById('tlWrap');
  const W = Math.max(wrap.offsetWidth-8, 400), H=56, bH=36, bY=(H-bH)/2;
  const n = emotions.length, sw = W/n;
  let svg = `<svg width="${W}" height="${H}" xmlns="http://www.w3.org/2000/svg" style="display:block;border-radius:8px">`;
  emotions.forEach((e,i) => {
    const x=i*sw, label=e.manual_label||e.emotion;
    const col=COL[label]||'#94a3b8', conf=Math.round(e.confidence*100);
    const op = conf < S.threshold ? 0.25 : 0.88;
    svg += `<rect x="${x+1}" y="${bY}" width="${sw-2}" height="${bH}" rx="4"
      fill="${col}" opacity="${op}" style="cursor:pointer"
      onclick="openAnn('${sid}',${i})"
      data-tip="${label.toUpperCase()} ${conf}% at ${e.time}">
      <title>${label.toUpperCase()} · ${conf}% · ${e.time}</title></rect>`;
    if (sw > 38) svg += `<text x="${x+sw/2}" y="${bY+bH/2+4}" text-anchor="middle"
      font-family="Inter" font-size="11" fill="white" pointer-events="none" opacity="${op}">${EMOJ[label]||''}</text>`;
    if (i===0 || i%Math.ceil(n/7)===0)
      svg += `<text x="${x+2}" y="${H-2}" font-family="Inter" font-size="8" fill="rgba(255,255,255,.25)" pointer-events="none">${e.time}</text>`;
  });
  svg += '</svg>';
  wrap.innerHTML = svg;

  const used = [...new Set(emotions.map(e=>e.manual_label||e.emotion))];
  document.getElementById('tlLegend').innerHTML = used.map(em =>
    `<div class="flex items-center gap-1 text-xs text-white/40">
      <span class="w-2.5 h-2.5 rounded-sm" style="background:${COL[em]}"></span>${em} (${emotions.filter(e=>(e.manual_label||e.emotion)===em).length})
    </div>`).join('');
}

// ──────────────────────────────────────────────────────────────
// ANNOTATION
// ──────────────────────────────────────────────────────────────
async function openAnn(sid, idx) {
  const r = await fetch(`/api/sessions/${sid}`);
  const d = await r.json();
  const e = d.emotions?.[idx]; if (!e) return;
  S.annSid=sid; S.annIdx=idx; S.selLabel=e.manual_label||e.emotion;
  document.getElementById('annInfo').textContent = `Segment ${idx} at ${e.time}`;
  document.getElementById('annPred').textContent = `${EMOJ[e.emotion]} ${e.emotion.toUpperCase()} (${Math.round(e.confidence*100)}%)`;
  document.getElementById('annFlag').checked = e.flagged||false;
  document.getElementById('annBtns').innerHTML = EMO.map(em =>
    `<button onclick="pickLabel('${em}')" id="al-${em}"
      class="flex flex-col items-center gap-0.5 p-1.5 rounded-lg border text-[10px] transition-all ${S.selLabel===em?'border-[#00ff9f] bg-[#00ff9f]/10 text-[#00ff9f]':'border-white/10 text-white/40 hover:border-white/30 hover:text-white'}">
      <span class="text-sm">${EMOJ[em]}</span>${em}</button>`).join('');
  // Blob playback
  const blobUrl = S.blobs[sid]?.[idx];
  const pw = document.getElementById('annPlayWrap');
  if (blobUrl) {
    pw.classList.remove('hidden');
    const aa = document.getElementById('annAudio');
    aa.src = blobUrl;
    aa.ontimeupdate = () => document.getElementById('annPlayProg').style.width=(aa.currentTime/aa.duration*100)+'%';
    aa.onended = () => document.getElementById('annPlayIco').setAttribute('icon','solar:play-linear');
  } else pw.classList.add('hidden');
  document.getElementById('annModal').classList.remove('hidden');
}
function pickLabel(em) {
  S.selLabel = em;
  EMO.forEach(e => {
    const b = document.getElementById(`al-${e}`);
    if (b) b.className = `flex flex-col items-center gap-0.5 p-1.5 rounded-lg border text-[10px] transition-all ${e===em?'border-[#00ff9f] bg-[#00ff9f]/10 text-[#00ff9f]':'border-white/10 text-white/40 hover:border-white/30 hover:text-white'}`;
  });
}
async function saveAnnotation() {
  if (!S.selLabel) { alert('Pick a label!'); return; }
  await fetch(`/api/sessions/${S.annSid}/annotate`,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:S.annIdx, manual_label:S.selLabel, flagged:document.getElementById('annFlag').checked})});
  document.getElementById('annModal').classList.add('hidden');
  // Refresh
  const r = await fetch(`/api/sessions/${S.annSid}`);
  const d = await r.json();
  renderTimeline(d.emotions, S.annSid);
  const old = document.getElementById(`cr-${S.annSid}-${S.annIdx}`);
  if (old) old.replaceWith(makeChunkRow(d.emotions[S.annIdx], S.annIdx, S.annSid, S.blobs[S.annSid]?.[S.annIdx]||null));
}
function toggleAnnPlay() {
  const a=document.getElementById('annAudio'), ic=document.getElementById('annPlayIco');
  a.paused?(a.play(),ic.setAttribute('icon','solar:pause-linear')):(a.pause(),ic.setAttribute('icon','solar:play-linear'));
}

// ──────────────────────────────────────────────────────────────
// LIVE RECORDING
// ──────────────────────────────────────────────────────────────
function switchTab(t) {
  const isUp = t==='up';
  document.getElementById('pUp').classList.toggle('hidden',!isUp);
  document.getElementById('pRec').classList.toggle('hidden',isUp);
  document.getElementById('uploadStream').classList.add('hidden');
  document.getElementById('liveStream').classList.add('hidden');
  const on='tab-on flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs transition-all';
  const off='flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-white/10 text-xs text-white/40 hover:text-white transition-all';
  document.getElementById('tUp').className = isUp?on+' border-[#00ff9f]/30':off;
  document.getElementById('tRec').className = !isUp?on+' border-[#00ff9f]/30':off;
  if (isUp && S.isRec) stopRec();
}

async function startRec() {
  if (!S.sid) { alert('Start a session first!'); return; }
  try { S.stream = await navigator.mediaDevices.getUserMedia({audio:true}); }
  catch(e) { alert('Mic denied: '+e.message); return; }
  S.ctx = new (window.AudioContext||window.webkitAudioContext)();
  S.analyser = S.ctx.createAnalyser(); S.analyser.fftSize=256;
  S.ctx.createMediaStreamSource(S.stream).connect(S.analyser);
  drawWave();
  S.isRec=true; S.recSec=0;
  document.getElementById('rIdle').classList.add('hidden');
  document.getElementById('rActive').classList.remove('hidden');
  document.getElementById('bRec').classList.add('hidden');
  document.getElementById('bStop').classList.remove('hidden');
  document.getElementById('liveStream').classList.remove('hidden');
  S.timerInt = setInterval(()=>{ S.recSec++; document.getElementById('rTimer').textContent=S.recSec+'s'; },1000);
  grabChunk(); S.recInt = setInterval(grabChunk, 3000);
}

function grabChunk() {
  if (!S.isRec) return;
  const chunks=[];
  const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')?'audio/webm;codecs=opus':'audio/webm';
  const mr = new MediaRecorder(S.stream,{mimeType:mime});
  mr.ondataavailable = ev => { if(ev.data.size>0) chunks.push(ev.data); };
  mr.onstop = () => {
    const blob = new Blob(chunks,{type:mime});
    sendChunk(blob, URL.createObjectURL(blob));
  };
  mr.start(); setTimeout(()=>{ if(mr.state!=='inactive') mr.stop(); }, 2800);
}

async function sendChunk(blob, blobUrl) {
  const fd=new FormData();
  fd.append('file',blob,'chunk.webm');
  fd.append('session_id',S.sid);
  const t0=Date.now();
  try {
    const res=await fetch('/api/detect',{method:'POST',body:fd});
    const d=await res.json();
    const lat=Date.now()-t0;
    if (d.status==='success' && d.emotions.length>0) {
      const e=d.emotions[0], idx=d.emotion_index;
      if (!S.blobs[S.sid]) S.blobs[S.sid]={};
      S.blobs[S.sid][idx] = blobUrl;
      e.blob_url = blobUrl;
      const c=Math.round(e.confidence*100);
      document.getElementById('rEmoji').textContent=e.emoji;
      document.getElementById('rLabel').textContent=e.emotion.toUpperCase();
      document.getElementById('rConf').textContent=c+'%';
      document.getElementById('rBar').style.width=c+'%';
      document.getElementById('rDesc').textContent=DES[e.emotion]||'';
      document.getElementById('latency').classList.remove('hidden');
      document.getElementById('latMs').textContent=lat;
      const li=document.getElementById('liveItems');
      li.prepend(makeChunkRow(e,idx,S.sid,blobUrl));
      while(li.children.length>10) li.removeChild(li.lastChild);
      // Refresh timeline
      const sr=await fetch(`/api/sessions/${S.sid}`);
      const sd=await sr.json();
      renderTimeline(sd.emotions,S.sid);
      document.getElementById('tlCard').classList.remove('hidden');
      refreshStats();
    }
  } catch(err){}
}

async function stopRec() {
  S.isRec=false;
  clearInterval(S.timerInt); clearInterval(S.recInt);
  cancelAnimationFrame(S.waveId);
  if(S.stream){S.stream.getTracks().forEach(t=>t.stop());S.stream=null;}
  if(S.ctx){S.ctx.close();S.ctx=null;}
  document.getElementById('rIdle').classList.remove('hidden');
  document.getElementById('rActive').classList.add('hidden');
  document.getElementById('bRec').classList.remove('hidden');
  document.getElementById('bStop').classList.add('hidden');
  document.getElementById('status-text').textContent='Stopped';
  const cv=document.getElementById('waveC');
  cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
  await loadSessions();
}

function drawWave() {
  const cv=document.getElementById('waveC');
  cv.width=cv.offsetWidth; cv.height=cv.offsetHeight;
  const ctx=cv.getContext('2d'), buf=new Uint8Array(S.analyser.frequencyBinCount);
  (function draw(){
    S.waveId=requestAnimationFrame(draw);
    S.analyser.getByteTimeDomainData(buf);
    ctx.clearRect(0,0,cv.width,cv.height);
    const g=ctx.createLinearGradient(0,0,cv.width,0);
    g.addColorStop(0,'rgba(0,229,204,.7)'); g.addColorStop(.5,'rgba(0,255,159,1)'); g.addColorStop(1,'rgba(0,229,204,.7)');
    ctx.lineWidth=2; ctx.strokeStyle=g; ctx.beginPath();
    const sw=cv.width/buf.length;
    buf.forEach((v,i)=>{ const y=(v/128)*(cv.height/2); i===0?ctx.moveTo(0,y):ctx.lineTo(i*sw,y); });
    ctx.lineTo(cv.width,cv.height/2); ctx.stroke();
  })();
}

// ──────────────────────────────────────────────────────────────
// THRESHOLD
// ──────────────────────────────────────────────────────────────
function setThreshold(v) {
  S.threshold=v;
  document.getElementById('sliderVal').textContent=v+'%';
}

// ──────────────────────────────────────────────────────────────
// EXPORT
// ──────────────────────────────────────────────────────────────
function doExportCSV() {
  if (!S.sid) { alert('No active session!'); return; }
  window.location.href=`/api/sessions/${S.sid}/export/csv`;
}

// ──────────────────────────────────────────────────────────────
// SESSIONS LIST
// ──────────────────────────────────────────────────────────────
async function clearAllSessions() {
  if (!confirm('Xóa TẤT CẢ sessions? Hành động này không thể hoàn tác!')) return;
  await fetch('/api/reset', {method: 'POST'});
  S.sid = null;
  S.blobs = {};
  document.getElementById('sessionBadge').classList.add('hidden');
  document.getElementById('sideSession').textContent = 'No active session';
  document.getElementById('tlCard').classList.add('hidden');
  document.getElementById('uploadItems').innerHTML = '';
  document.getElementById('liveItems').innerHTML = '';
  document.getElementById('rEmoji').textContent = '🎯';
  document.getElementById('rLabel').textContent = 'Waiting...';
  document.getElementById('rConf').textContent = '--%';
  document.getElementById('rBar').style.width = '0%';
  await loadSessions();
  await refreshStats();
  alert('✅ Đã xóa tất cả sessions!');
}

async function loadSessions() {
  const r=await fetch('/api/sessions'), d=await r.json();
  const cont=document.getElementById('sessList');
  const cA=document.getElementById('cmpA'), cB=document.getElementById('cmpB');
  const prevA=cA.value, prevB=cB.value;
  cA.innerHTML='<option value="">-- select --</option>';
  cB.innerHTML='<option value="">-- select --</option>';

  if (!d.sessions||d.sessions.length===0) {
    cont.innerHTML='<p class="text-white/20 text-sm text-center py-8">No sessions yet.</p>'; return;
  }
  cont.innerHTML='';
  [...d.sessions].reverse().forEach(s=>{
    const n=s.emotions.length, avg=n?Math.round(s.emotions.reduce((a,e)=>a+e.confidence,0)/n*100):0;
    const prev5=s.emotions.slice(0,5).map(e=>EMOJ[e.manual_label||e.emotion]||'').join('');
    const div=document.createElement('div');
    div.className='glass gh rounded-xl p-4 flex items-center justify-between gap-4';
    div.innerHTML=`
      <div class="flex items-center gap-3">
        <div class="w-9 h-9 rounded-full bg-white/5 flex items-center justify-center text-xs font-medium text-[#00ff9f]">${s.meta.subject_id.slice(-3)}</div>
        <div>
          <p class="text-sm font-medium text-white">${s.meta.subject_id}
            <span class="ml-1 text-xs text-white/25 font-normal">${s.meta.gender||''} ${s.meta.age?s.meta.age+'y':''}</span></p>
          <p class="text-[10px] text-white/30">${s.meta.condition} · ${n} segments · ${new Date(s.created_at).toLocaleString()}</p>
        </div>
      </div>
      <div class="flex items-center gap-3">
        <span class="text-xs text-[#00ff9f]">${avg}%</span>
        <span class="hidden sm:block">${prev5}</span>
        <button onclick="viewSess('${s.session_id}')" class="w-7 h-7 glass border border-white/10 text-white/40 hover:text-[#00ff9f] flex items-center justify-center rounded">
          <iconify-icon icon="solar:eye-linear" class="text-xs"></iconify-icon></button>
        <a href="/api/sessions/${s.session_id}/export/csv" class="w-7 h-7 glass border border-white/10 text-white/40 hover:text-[#00e5cc] flex items-center justify-center rounded">
          <iconify-icon icon="solar:download-linear" class="text-xs"></iconify-icon></a>
        <a href="/api/sessions/${s.session_id}/report" target="_blank" class="w-7 h-7 glass border border-white/10 text-white/40 hover:text-white flex items-center justify-center rounded">
          <iconify-icon icon="solar:file-text-linear" class="text-xs"></iconify-icon></a>
      </div>`;
    cont.appendChild(div);
    const o1=new Option(`${s.meta.subject_id} (${n} segs · ${new Date(s.created_at).toLocaleDateString()})`,s.session_id);
    const o2=new Option(`${s.meta.subject_id} (${n} segs · ${new Date(s.created_at).toLocaleDateString()})`,s.session_id);
    if(s.session_id===prevA) o1.selected=true;
    if(s.session_id===prevB) o2.selected=true;
    cA.appendChild(o1); cB.appendChild(o2);
  });
}
async function viewSess(sid) {
  S.sid=sid;
  document.getElementById('reportLink').href=`/api/sessions/${sid}/report`;
  const r=await fetch(`/api/sessions/${sid}`);
  const d=await r.json();
  renderTimeline(d.emotions,sid);
  document.getElementById('tlCard').classList.remove('hidden');
  document.getElementById('analyze').scrollIntoView({behavior:'smooth'});
}

// ──────────────────────────────────────────────────────────────
// COMPARE
// ──────────────────────────────────────────────────────────────
async function runCompare() {
  const idA=document.getElementById('cmpA').value, idB=document.getElementById('cmpB').value;
  if (!idA||!idB||idA===idB) { alert('Select two different sessions!'); return; }
  const [rA,rB]=await Promise.all([fetch(`/api/sessions/${idA}`),fetch(`/api/sessions/${idB}`)]);
  const [dA,dB]=await Promise.all([rA.json(),rB.json()]);
  function freq(ems){ const f={}; ems.forEach(e=>{ const l=e.manual_label||e.emotion; f[l]=(f[l]||0)+1; }); return f; }
  const fA=freq(dA.emotions), fB=freq(dB.emotions);
  const all=[...new Set([...Object.keys(fA),...Object.keys(fB)])];

  let html=`<div class="grid grid-cols-1 sm:grid-cols-2 gap-5">`;
  [{d:dA,f:fA,color:'#00ff9f',lbl:'A'},{d:dB,f:fB,color:'#00e5cc',lbl:'B'}].forEach(({d,f,color,lbl})=>{
    const n=d.emotions.length||1;
    const avg=d.emotions.length?Math.round(d.emotions.reduce((a,e)=>a+e.confidence,0)/n*100):0;
    html+=`<div class="glass rounded-xl p-4">
      <p class="text-xs font-medium mb-1" style="color:${color}">Session ${lbl} — ${d.meta.subject_id}</p>
      <p class="text-[10px] text-white/25 mb-3">${d.meta.condition} · age ${d.meta.age||'?'} · ${d.meta.gender||'?'} · avg ${avg}%</p>
      ${all.map(em=>{ const c=f[em]||0,p=Math.round(c/n*100); return `
        <div class="flex items-center gap-2 mb-1.5">
          <span class="text-xs text-white/40 w-20 text-right capitalize">${EMOJ[em]} ${em}</span>
          <div class="flex-grow bg-[#0a0e18] rounded-full h-1.5"><div class="h-full rounded-full" style="width:${p}%;background:${COL[em]}"></div></div>
          <span class="text-xs text-white/40 w-7">${p}%</span>
        </div>`; }).join('')}
    </div>`;
  });
  html+=`</div>
  <div class="glass rounded-xl p-4 mt-4">
    <p class="text-xs font-medium text-white mb-3">Difference A − B</p>
    <div class="flex flex-wrap gap-x-5 gap-y-2">
    ${all.map(em=>{
      const tA=dA.emotions.length||1, tB=dB.emotions.length||1;
      const d=Math.round((fA[em]||0)/tA*100-(fB[em]||0)/tB*100);
      return `<div class="flex items-center gap-1.5 text-xs"><span>${EMOJ[em]}</span><span class="text-white/40">${em}</span>
        <span class="${d>0?'text-[#00ff9f]':d<0?'text-red-400':'text-white/30'} font-medium">${d>0?'+':''}${d}%</span></div>`;
    }).join('')}
    </div>
  </div>`;
  document.getElementById('cmpResult').innerHTML=html;
}

// ──────────────────────────────────────────────────────────────
// ANALYTICS
// ──────────────────────────────────────────────────────────────
function updateAnalytics(ems) {
  if(!ems||!ems.length) return;
  const f={};
  ems.forEach(e=>{ const l=e.manual_label||e.emotion; f[l]=(f[l]||0)+1; });
  const sorted=Object.entries(f).sort((a,b)=>b[1]-a[1]);
  const n=ems.length, [top]=sorted;
  document.getElementById('an-em').textContent=EMOJ[top[0]]||'🎯';
  document.getElementById('an-name').textContent=top[0];
  document.getElementById('an-pct').textContent=Math.round(top[1]/n*100)+'% of total';
  document.getElementById('an-dist').innerHTML=sorted.map(([em,c])=>{
    const p=Math.round(c/n*100);
    return `<div class="flex items-center gap-3">
      <span class="text-xs text-white/40 w-20 text-right capitalize">${em}</span>
      <div class="flex-grow bg-[#0a0e18] rounded-full h-1.5"><div class="h-full rounded-full transition-all" style="width:${p}%;background:${COL[em]}"></div></div>
      <span class="text-xs text-white/40 w-7">${p}%</span></div>`;
  }).join('');
  // Confidence histogram
  const bk=new Array(10).fill(0);
  ems.forEach(e=>{ bk[Math.min(9,Math.floor(e.confidence*10))]++; });
  const mx=Math.max(...bk,1);
  document.getElementById('an-hist').innerHTML=bk.map((v,i)=>
    `<div class="flex-1 flex flex-col justify-end gap-0.5">
      <div class="rounded-sm" style="height:${Math.max(2,Math.round(v/mx*48))}px;background:${v?'#00ff9f':'rgba(255,255,255,.05)'}"></div>
      <span class="text-[8px] text-white/20 text-center">${i*10}</span>
    </div>`).join('');
}

async function refreshStats() {
  const r=await fetch('/api/sessions'), d=await r.json();
  const all=d.sessions||[];
  const ems=all.flatMap(s=>s.emotions);
  const subs=new Set(all.map(s=>s.meta.subject_id)).size;
  const avg=ems.length?Math.round(ems.reduce((a,e)=>a+e.confidence,0)/ems.length*100):0;
  document.getElementById('st-s').textContent=all.length;
  document.getElementById('st-d').textContent=ems.length;
  document.getElementById('st-c').textContent=avg>0?avg+'%':'--%';
  document.getElementById('st-sb').textContent=subs;
  if(ems.length) updateAnalytics(ems);
}

function showErr(msg) {
  document.getElementById('rEmoji').textContent='❌';
  document.getElementById('rLabel').textContent='Error';
  document.getElementById('rDesc').textContent=msg;
  document.getElementById('status-text').textContent='Error';
}

// Boot
loadSessions(); refreshStats();
</script>
</body>
</html>'''

# =============================================================
# ROUTES
# =============================================================

@app.route('/')
def index():
    return render_template_string(HTML), 200, {'Content-Type': 'text/html; charset=utf-8'}


# ── SESSION CRUD ─────────────────────────────────────────────────────

@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    return jsonify({'sessions': list(sessions.values()), 'total': len(sessions)})


@app.route('/api/sessions', methods=['POST'])
def create_session():
    meta = request.get_json()
    sid = str(uuid.uuid4())
    sessions[sid] = {
        'session_id': sid,
        'meta': meta,
        'emotions': [],
        'created_at': datetime.now().isoformat()
    }
    _save_sessions()
    return jsonify({'session_id': sid, 'status': 'created'})


@app.route('/api/sessions/<sid>', methods=['GET'])
def get_session(sid):
    s = sessions.get(sid)
    return jsonify(s) if s else (jsonify({'error': 'Not found'}), 404)


@app.route('/api/sessions/<sid>/annotate', methods=['POST'])
def annotate(sid):
    s = sessions.get(sid)
    if not s:
        return jsonify({'error': 'Not found'}), 404
    body = request.get_json()
    idx = body.get('index')
    if idx is None or idx >= len(s['emotions']):
        return jsonify({'error': 'Bad index'}), 400
    s['emotions'][idx]['manual_label'] = body.get('manual_label')
    s['emotions'][idx]['flagged'] = body.get('flagged', False)
    _save_sessions()
    return jsonify({'status': 'ok'})


# ── CSV EXPORT ────────────────────────────────────────────────────────

@app.route('/api/sessions/<sid>/export/csv')
def export_csv(sid):
    s = sessions.get(sid)
    if not s:
        return jsonify({'error': 'Not found'}), 404
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['session_id','subject_id','age','gender','condition','notes',
                'segment_index','time_offset','predicted_emotion','manual_label',
                'final_label','confidence','flagged','session_created_at'])
    m = s['meta']
    for i, e in enumerate(s['emotions']):
        w.writerow([sid, m.get('subject_id',''), m.get('age',''), m.get('gender',''),
                    m.get('condition',''), m.get('notes',''), i, e.get('time',''),
                    e.get('emotion',''), e.get('manual_label','') or '',
                    e.get('manual_label') or e.get('emotion',''),
                    f"{e.get('confidence',0):.4f}", e.get('flagged',False),
                    s.get('created_at','')])
    resp = make_response(buf.getvalue())
    resp.headers['Content-Type'] = 'text/csv'
    resp.headers['Content-Disposition'] = f'attachment; filename=session_{sid[:8]}_{m.get("subject_id","")}.csv'
    return resp


# ── HTML REPORT (print to PDF) ────────────────────────────────────────

@app.route('/api/sessions/<sid>/report')
def report(sid):
    s = sessions.get(sid)
    if not s: return "Not found", 404
    m = s['meta']
    ems = s['emotions']
    n = len(ems)
    avg_c = round(sum(e['confidence'] for e in ems)/n*100, 1) if n else 0

    freq = {}
    for e in ems:
        lbl = e.get('manual_label') or e['emotion']
        freq[lbl] = freq.get(lbl, 0) + 1
    sf_freq = sorted(freq.items(), key=lambda x: -x[1])

    EMOJ_PY = {'angry':'😠','calm':'😌','disgust':'😒','fearful':'😨','happy':'😊','neutral':'😐','sad':'😢','surprised':'😲'}
    COL_PY  = {'angry':'#ef4444','calm':'#3b82f6','disgust':'#f97316','fearful':'#6b7280','happy':'#22c55e','neutral':'#94a3b8','sad':'#8b5cf6','surprised':'#f59e0b'}

    # Timeline
    tl = ''
    if ems:
        sw = max(16, min(72, 740//n))
        for e in ems:
            lbl = e.get('manual_label') or e['emotion']
            col = COL_PY.get(lbl,'#94a3b8')
            conf = round(e['confidence']*100)
            ann = '★' if e.get('manual_label') else ''
            op = 0.4 if e.get('flagged') else 0.9
            etime = e.get('time', '')
            tl += f'<div title="{lbl} {conf}% at {etime}" style="display:inline-flex;align-items:center;justify-content:center;width:{sw}px;height:38px;background:{col};border-radius:4px;margin:1px;opacity:{op};font-size:10px;color:white;cursor:default">{ann}</div>'

    dist = ''.join(f'''<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
      <span style="width:100px;text-align:right;font-size:13px;color:#555">{EMOJ_PY.get(l,'')} {l}</span>
      <div style="flex:1;background:#f0f0f0;border-radius:4px;height:14px">
        <div style="width:{round(c/n*100) if n else 0}%;height:100%;background:{COL_PY.get(l,"#94a3b8")};border-radius:4px"></div></div>
      <span style="width:36px;font-size:12px;color:#666">{round(c/n*100) if n else 0}%</span>
    </div>''' for l,c in sf_freq)

    rows = ''.join(f'''<tr style="border-bottom:1px solid #f5f5f5">
      <td style="padding:5px 8px;color:#888">{i}</td>
      <td style="padding:5px 8px;color:#888">{e.get("time","")}</td>
      <td style="padding:5px 8px"><span style="background:{COL_PY.get(e.get("manual_label") or e["emotion"],"#94a3b8")};color:white;padding:2px 8px;border-radius:10px;font-size:11px">{e.get("manual_label") or e["emotion"]}</span></td>
      <td style="padding:5px 8px;color:#777;font-size:12px">{e.get("emotion","")}</td>
      <td style="padding:5px 8px;color:#777">{round(e.get("confidence",0)*100)}%</td>
      <td style="padding:5px 8px;font-size:11px;color:#f59e0b">{"★ edited" if e.get("manual_label") and e["manual_label"]!=e["emotion"] else ""}</td>
      <td style="padding:5px 8px;font-size:11px;color:#ef4444">{"⚠ uncertain" if e.get("flagged") else ""}</td>
    </tr>''' for i,e in enumerate(ems))

    ann_n = sum(1 for e in ems if e.get('manual_label'))
    flg_n = sum(1 for e in ems if e.get('flagged'))

    html = f'''<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>Report {m.get("subject_id","")} {s.get("created_at","")[:10]}</title>
<style>
  *{{box-sizing:border-box}}body{{font-family:Arial,sans-serif;max-width:820px;margin:32px auto;color:#222;font-size:14px;padding:0 16px}}
  h1{{color:#1e3a5f;border-bottom:3px solid #00cc80;padding-bottom:8px;margin-bottom:4px}}
  h2{{color:#1e3a5f;font-size:15px;margin:24px 0 8px}}
  .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;background:#f8fafc;border-radius:8px;padding:14px;margin:12px 0}}
  .cell .lbl{{font-size:10px;color:#888;text-transform:uppercase;letter-spacing:.5px}}
  .cell .val{{font-size:20px;font-weight:700;color:#1e3a5f;margin-top:2px}}
  table{{width:100%;border-collapse:collapse}}th{{background:#1e3a5f;color:white;padding:7px 8px;text-align:left;font-size:12px}}
  @media print{{.noprint{{display:none!important}}}}
</style></head><body>
<div class="noprint" style="margin-bottom:16px">
  <button onclick="window.print()" style="padding:7px 18px;background:#1e3a5f;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:13px">🖨 Print / Save as PDF</button>
</div>
<h1>🔬 EmotiDetect Research Report</h1>
<p style="color:#999;font-size:11px">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} · Session {sid[:16]}...</p>
<h2>Subject</h2>
<div class="grid">
  <div class="cell"><div class="lbl">Subject ID</div><div class="val">{m.get("subject_id","--")}</div></div>
  <div class="cell"><div class="lbl">Age</div><div class="val">{m.get("age","--")}</div></div>
  <div class="cell"><div class="lbl">Gender</div><div class="val">{m.get("gender","--")}</div></div>
  <div class="cell"><div class="lbl">Condition</div><div class="val" style="font-size:15px">{m.get("condition","--")}</div></div>
  <div class="cell"><div class="lbl">Notes</div><div class="val" style="font-size:12px">{m.get("notes","--")}</div></div>
  <div class="cell"><div class="lbl">Date</div><div class="val" style="font-size:12px">{s.get("created_at","")[:10]}</div></div>
</div>
<h2>Statistics</h2>
<div class="grid">
  <div class="cell"><div class="lbl">Segments</div><div class="val">{n}</div></div>
  <div class="cell"><div class="lbl">Avg Confidence</div><div class="val" style="color:#16a34a">{avg_c}%</div></div>
  <div class="cell"><div class="lbl">Annotated</div><div class="val" style="color:#d97706">{ann_n}</div></div>
  <div class="cell"><div class="lbl">Flagged</div><div class="val" style="color:#dc2626">{flg_n}</div></div>
  <div class="cell"><div class="lbl">Dominant</div><div class="val" style="font-size:14px">{EMOJ_PY.get(sf_freq[0][0],"") + " " + sf_freq[0][0] if sf_freq else "--"}</div></div>
</div>
<h2>Emotion Timeline</h2>
<div style="background:#0a0e18;border-radius:8px;padding:12px;overflow-x:auto;line-height:1">{tl}</div>
<p style="font-size:11px;color:#999;margin-top:4px">Each bar = 3s segment. ★ = manually annotated. ⚠ = flagged uncertain.</p>
<h2>Distribution</h2>{dist}
<h2>Segment Detail</h2>
<table><tr><th>#</th><th>Time</th><th>Final Label</th><th>Predicted</th><th>Confidence</th><th>Note</th><th>Flag</th></tr>
{rows}</table>
<p style="margin-top:32px;font-size:10px;color:#bbb;border-top:1px solid #eee;padding-top:10px">
  EmotiDetect Research Edition · CNN Speech Emotion Recognition · {datetime.now().year}</p>
</body></html>'''
    return html, 200, {'Content-Type': 'text/html; charset=utf-8'}


# ── DETECT ────────────────────────────────────────────────────────────

@app.route('/api/detect', methods=['POST'])
def detect():
    tmp_path = None
    chunk_paths = []
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file'}), 400

        file = request.files['file']
        sid  = request.form.get('session_id')

        fd, tmp_path = tempfile.mkstemp(suffix='.wav')
        os.close(fd)
        file.save(tmp_path)

        audio, sr = librosa.load(tmp_path, sr=16000)
        chunk_s  = 3.0
        n_chunks = max(1, int(np.ceil(len(audio)/sr/chunk_s)))

        sess = sessions.get(sid) if sid else None
        start_idx = len(sess['emotions']) if sess else 0

        results = []
        for i in range(n_chunks):
            s_samp = int(i*chunk_s*sr)
            e_samp = int((i+1)*chunk_s*sr)
            chunk  = audio[s_samp:e_samp]

            fd2, cp = tempfile.mkstemp(suffix='.wav')
            os.close(fd2)
            sf.write(cp, chunk, sr)
            chunk_paths.append(cp)

            res = predictor.predict(cp)
            if not res.get('error'):
                entry = {
                    'time': f"{i*chunk_s:.1f}s",
                    'emotion': res['emotion'],
                    'confidence': float(res['confidence']),
                    'emoji': res['emoji'],
                    'manual_label': None,
                    'flagged': False
                }
                results.append(entry)
                if sess:
                    sess['emotions'].append(entry)

        if sess:
            _save_sessions()
        return jsonify({
            'status': 'success',
            'emotions': results,
            'count': len(results),
            'session_id': sid,
            'emotion_index': start_idx
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    finally:
        for cp in chunk_paths:
            try: os.unlink(cp)
            except: pass
        if tmp_path:
            try: os.unlink(tmp_path)
            except: pass


@app.route('/api/reset', methods=['POST'])
def reset_sessions():
    """Xoa toan bo sessions (dung truoc khi show demo)"""
    global sessions
    sessions = {}
    _save_sessions()
    return jsonify({'status': 'ok', 'message': 'All sessions cleared'})


@app.route('/api/health')
def health():
    return jsonify({'status': 'healthy', 'sessions': len(sessions)})


# =============================================================
if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════╗
    ║  🔬 EMOTIDETECT RESEARCH EDITION v3.0        ║
    ║  ✅ Session + Subject Metadata               ║
    ║  ✅ Timeline Chart (clickable)               ║
    ║  ✅ Playback per chunk (live)                ║
    ║  ✅ Manual Annotation Mode                   ║
    ║  ✅ Confidence Threshold Slider              ║
    ║  ✅ Export CSV (SPSS/R/Python ready)         ║
    ║  ✅ HTML Report → Print to PDF               ║
    ║  ✅ Inter-session Comparison                 ║
    ║  ✅ Live Recording + Realtime Detection      ║
    ║                                              ║
    ║  http://localhost:8000                       ║
    ╚══════════════════════════════════════════════╝
    """)
    port = int(os.environ.get("PORT", 7860))
    app.run(debug=False, host="0.0.0.0", port=port)