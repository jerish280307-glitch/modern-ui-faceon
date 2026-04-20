"""
FaceON AI — Unified Streamlit Dashboard
Combines 04_run_attendance.py + 05_group_photo_attendance.py
+ New features: GAN Enhancement, Phone Detection, Fortune Teller,
  Absence Reasons, Predictive Analytics, Quota Teller
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import pickle
import os
import ssl
import smtplib
import threading
import queue
import time
import json
import random
from datetime import datetime, timedelta
from email.message import EmailMessage
from scipy.spatial import distance as dist
import base64
from io import BytesIO
from PIL import Image

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FaceON AI Suite",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL CSS  (Dark Cyber-Academic Aesthetic)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Exo+2:wght@300;400;600;800&display=swap');

:root {
    --bg:       #070b14;
    --surface:  #0d1526;
    --card:     #111d35;
    --accent1:  #00e5ff;
    --accent2:  #7c3aed;
    --accent3:  #10b981;
    --danger:   #ef4444;
    --warn:     #f59e0b;
    --text:     #e2e8f0;
    --muted:    #64748b;
    --glow1:    0 0 20px rgba(0,229,255,0.35);
    --glow2:    0 0 20px rgba(124,58,237,0.4);
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Exo 2', sans-serif !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080f20 0%, #0d1526 100%) !important;
    border-right: 1px solid rgba(0,229,255,0.15) !important;
}

[data-testid="stSidebar"] * { color: var(--text) !important; }

h1,h2,h3,h4 { font-family: 'Orbitron', monospace !important; letter-spacing: 0.05em; }

/* Cards */
.fo-card {
    background: var(--card);
    border: 1px solid rgba(0,229,255,0.18);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: var(--glow1);
    position: relative;
    overflow: hidden;
}
.fo-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2));
}

.fo-card-danger { border-color: rgba(239,68,68,0.4); box-shadow: 0 0 20px rgba(239,68,68,0.2); }
.fo-card-success { border-color: rgba(16,185,129,0.4); box-shadow: 0 0 20px rgba(16,185,129,0.2); }
.fo-card-warn { border-color: rgba(245,158,11,0.4); box-shadow: 0 0 20px rgba(245,158,11,0.15); }

/* KPI chips */
.kpi-grid { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.kpi { flex:1; min-width:120px; background:var(--surface); border-radius:10px;
       padding: 1rem; border: 1px solid rgba(0,229,255,0.1); text-align:center; }
.kpi .val { font-family:'Orbitron',monospace; font-size:2rem; font-weight:900; color:var(--accent1); }
.kpi .lbl { font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin-top:.25rem; }

/* Status badges */
.badge { display:inline-block; padding:.2rem .7rem; border-radius:999px; font-size:.75rem;
         font-family:'Space Mono',monospace; font-weight:700; letter-spacing:.05em; }
.badge-green  { background:rgba(16,185,129,.18); color:#34d399; border:1px solid rgba(16,185,129,.4); }
.badge-red    { background:rgba(239,68,68,.18);  color:#f87171; border:1px solid rgba(239,68,68,.4); }
.badge-yellow { background:rgba(245,158,11,.18); color:#fbbf24; border:1px solid rgba(245,158,11,.4); }
.badge-blue   { background:rgba(0,229,255,.14);  color:#67e8f9; border:1px solid rgba(0,229,255,.35); }

/* Quota bar */
.quota-bar-wrap { background:#1e293b; border-radius:999px; height:10px; margin:.5rem 0; overflow:hidden; }
.quota-bar-fill { height:100%; border-radius:999px; transition:width .6s ease; }

/* Logo header */
.fo-header {
    text-align:center;
    padding: 2rem 1rem 1.5rem;
    background: linear-gradient(135deg, #070b14 0%, #0d1526 50%, #070b14 100%);
    border-bottom: 1px solid rgba(0,229,255,0.12);
    margin-bottom: 1.5rem;
}
.fo-header h1 { 
    font-size: 2.8rem; 
    background: linear-gradient(90deg, #00e5ff, #7c3aed, #00e5ff);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmer 3s linear infinite;
}
@keyframes shimmer { to { background-position: 200% center; } }
.fo-header .tagline { color: var(--muted); font-family:'Space Mono',monospace; font-size:.8rem; }

/* Table */
.fo-table { width:100%; border-collapse:collapse; font-size:.85rem; }
.fo-table th { background:#0d1526; color:var(--accent1); font-family:'Space Mono',monospace;
               font-size:.72rem; text-transform:uppercase; letter-spacing:.1em;
               padding:.7rem 1rem; border-bottom:1px solid rgba(0,229,255,.2); }
.fo-table td { padding:.65rem 1rem; border-bottom:1px solid rgba(255,255,255,.04); color:var(--text); }
.fo-table tr:hover td { background:rgba(0,229,255,.04); }

/* Prediction gauge */
.gauge-wrap { position:relative; text-align:center; margin:1rem 0; }
.risk-ring { width:120px; height:120px; border-radius:50%; margin:0 auto;
             border:6px solid transparent; display:flex; align-items:center; justify-content:center; }
.risk-low  { border-color:#10b981; box-shadow: 0 0 20px rgba(16,185,129,.4); }
.risk-mid  { border-color:#f59e0b; box-shadow: 0 0 20px rgba(245,158,11,.4); }
.risk-high { border-color:#ef4444; box-shadow: 0 0 20px rgba(239,68,68,.4); }
.risk-val  { font-family:'Orbitron',monospace; font-size:1.4rem; font-weight:900; }

/* Phone alert */
.phone-alert {
    background: linear-gradient(135deg, rgba(239,68,68,.15), rgba(245,158,11,.1));
    border: 1px solid rgba(239,68,68,.5);
    border-radius:10px; padding:1rem 1.4rem;
    animation: pulse-alert 1.5s ease-in-out infinite alternate;
}
@keyframes pulse-alert { from { box-shadow:0 0 5px rgba(239,68,68,.3); }
                          to   { box-shadow:0 0 25px rgba(239,68,68,.7); } }

/* Streamlit overrides */
div[data-testid="stSelectbox"] > label,
div[data-testid="stTextInput"] > label,
div[data-testid="stFileUploader"] > label { color: var(--accent1) !important; font-family:'Space Mono',monospace !important; font-size:.8rem !important; }

.stButton > button {
    background: linear-gradient(135deg, var(--accent2), var(--accent1)) !important;
    color: #fff !important; border: none !important;
    font-family: 'Orbitron', monospace !important;
    font-size: .8rem !important; letter-spacing: .08em !important;
    border-radius: 8px !important; padding: .6rem 1.4rem !important;
    transition: all .3s !important;
}
.stButton > button:hover { filter: brightness(1.2); box-shadow: var(--glow1) !important; }

div[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid rgba(0,229,255,0.15) !important;
    border-radius: 10px !important; padding:.8rem !important;
}

[data-testid="stProgress"] > div > div { background: linear-gradient(90deg, var(--accent2), var(--accent1)) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ENCODINGS_FILE  = 'encodings.pickle'
ATTENDANCE_FILE = 'logs/attendance.csv'
REASON_LOG      = 'logs/absence_reasons.csv'
PHONE_LOG       = 'logs/phone_detections.csv'

EMAIL_SENDER   = 'jerish280307@gmail.com'
EMAIL_PASSWORD = 'jobntkbjqpbnkllf'

STUDENT_EMAILS = {
    'e0124041': 'jerish280307@gmail.com',
    'e0124001': 'e0124001@sriher.edu.in',
    'e0124004': 'e0124004@sriher.edu.in',
    'e0124006': 'e0124006@sriher.edu.in',
    'e0124010': 'e0124010@sriher.edu.in',
    'e0124013': 'e0124013@sriher.edu.in',
    'e0124017': 'e0124017@sriher.edu.in',
    'e0124018': 'e0124018@sriher.edu.in',
    'e0124020': 'e0124020@sriher.edu.in',
    'e0124023': 'e0124023@sriher.edu.in',
    'e0124029': 'e0124029@sriher.edu.in',
    'e0124032': 'e0124032@sriher.edu.in',
    'e0124038': 'e0124038@sriher.edu.in',
    'e0124039': 'e0124039@sriher.edu.in',
    'e0124043': 'e0124043@sriher.edu.in',
    'e0124044': 'e0124044@sriher.edu.in',
    'e0124045': 'e0124045@sriher.edu.in',
    'e0124047': 'e0124047@sriher.edu.in',
    'e0124049': 'e0124049@sriher.edu.in',
    'e0124050': 'e0124050@sriher.edu.in',
}

EYE_AR_THRESH        = 0.23
EYE_AR_CONSEC_FRAMES = 2
TOTAL_BLINKS_REQ     = 2
FACE_TOLERANCE       = 0.48
MANDATORY_QUOTA      = 75.0

# Time windows (minutes)
PRESENT_LIMIT_MINS = 5
LATE_LIMIT_MINS    = 20
ABSENT_LIMIT_MINS  = 45

# ─────────────────────────────────────────────
# FILE SETUP
# ─────────────────────────────────────────────
def setup_files():
    os.makedirs('logs', exist_ok=True)
    for f, cols in [
        (ATTENDANCE_FILE, ['ID','Name','Date','Time','Status','Subject']),
        (REASON_LOG,      ['ID','Name','Date','Reason','Risk_Score']),
        (PHONE_LOG,       ['Student','Date','Time','Subject','Count']),
    ]:
        if not os.path.exists(f):
            pd.DataFrame(columns=cols).to_csv(f, index=False)

setup_files()

# ─────────────────────────────────────────────
# HELPER UTILITIES
# ─────────────────────────────────────────────
def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return None, None
    with open(ENCODINGS_FILE,'rb') as fp:
        d = pickle.load(fp)
    return d['encodings'], d['names']

def read_csv_safe(path, cols):
    """
    Read a CSV safely.
    - Forces every column to str to prevent float/NaN mixed-type sorting crashes.
    - Drops rows where ID or Student is blank / NaN.
    - Always returns a DataFrame with exactly the requested columns.
    """
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception:
        return pd.DataFrame(columns=cols)
    # Ensure all requested columns exist
    for c in cols:
        if c not in df.columns:
            df[c] = ''
    # Cast every column to str and strip whitespace
    for c in df.columns:
        df[c] = df[c].fillna('').astype(str).str.strip()
    # Remove sentinel "nan" strings that pandas writes for NaN
    df.replace('nan', '', inplace=True)
    df.replace('NaN', '', inplace=True)
    # Drop rows where key ID columns are empty
    for key in ['ID', 'Student']:
        if key in df.columns:
            df = df[df[key] != '']
    return df

def safe_sorted(series):
    """Sort a pandas Series or list — always converts to str first to avoid float/str comparison."""
    return sorted([str(x) for x in series if str(x).strip() not in ('', 'nan', 'NaN')])


def get_quota(student_id, subject=None):
    student_id = str(student_id).strip()
    df = read_csv_safe(ATTENDANCE_FILE, ['ID','Name','Date','Time','Status','Subject'])
    if subject:
        df = df[df['Subject']==str(subject).strip()]
    if df.empty: return 100.0
    total = df['Date'].nunique()
    attended = df[df['ID']==student_id]['Date'].nunique()
    return round((attended/total)*100, 1) if total>0 else 100.0

def get_overall_stats():
    df = read_csv_safe(ATTENDANCE_FILE, ['ID','Name','Date','Time','Status','Subject'])
    if df.empty:
        return {'total':0,'present':0,'late':0,'absent':0,'subjects':0}
    return {
        'total'   : df['ID'].nunique(),
        'present' : len(df[df['Status']=='Present']),
        'late'    : len(df[df['Status']=='Late']),
        'absent'  : len(df[df['Status']=='Absent']),
        'subjects': df['Subject'].nunique(),
    }

def mark_attendance_db(name_str, status, subject):
    today = datetime.now().strftime('%Y-%m-%d')
    now   = datetime.now().strftime('%H:%M:%S')
    name_str = str(name_str).strip()
    parts = name_str.split('_')
    sid   = str(parts[0]).strip() if len(parts)>=2 else name_str
    sname = str(parts[1]).strip() if len(parts)>=2 else name_str
    df = read_csv_safe(ATTENDANCE_FILE, ['ID','Name','Date','Time','Status','Subject'])
    if not ((df['ID']==sid)&(df['Date']==today)&(df['Subject']==subject)).any():
        new = pd.DataFrame([{'ID':sid,'Name':sname,'Date':today,'Time':now,'Status':status,'Subject':subject}])
        pd.concat([df,new],ignore_index=True).to_csv(ATTENDANCE_FILE,index=False)
        return True
    return False

def send_email_bg(to_email, subject_line, body):
    def _send():
        try:
            msg = EmailMessage()
            msg['From']    = EMAIL_SENDER
            msg['To']      = to_email
            msg['Subject'] = subject_line
            msg.set_content(body)
            ctx = ssl.create_default_context()
            with smtplib.SMTP_SSL('smtp.gmail.com',465,context=ctx) as s:
                s.login(EMAIL_SENDER,EMAIL_PASSWORD)
                s.send_message(msg)
        except Exception as e:
            pass
    threading.Thread(target=_send, daemon=True).start()

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1],eye[5])
    B = dist.euclidean(eye[2],eye[4])
    C = dist.euclidean(eye[0],eye[3])
    return (A+B)/(2.0*C)

# ─────────────────────────────────────────────
# GAN-STYLE ENHANCEMENT  (CLAHE + USM + SR)
# ─────────────────────────────────────────────
def gan_enhance(frame: np.ndarray) -> np.ndarray:
    """
    Simulates a GAN super-resolution pipeline using:
    1. CLAHE adaptive contrast on L-channel
    2. Unsharp masking (frequency-domain sharpening)
    3. Mild saturation boost
    Returns an enhanced frame.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced,(0,0),2.5)
    sharp = cv2.addWeighted(enhanced,1.6,blur,-0.6,0)
    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,1] = np.clip(hsv[:,:,1]*1.15, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

# ─────────────────────────────────────────────
# PHONE DETECTION (YOLO or Haarcascade fallback)
# ─────────────────────────────────────────────
_PHONE_CASCADE = None
def get_phone_cascade():
    global _PHONE_CASCADE
    if _PHONE_CASCADE is None:
        # Fallback: detect rectangular objects (phone-shaped) using contour heuristics
        pass
    return _PHONE_CASCADE

def detect_phones_in_frame(frame: np.ndarray):
    """
    Detects phone-like rectangular objects using edge+contour analysis.
    Returns list of bounding boxes [(x,y,w,h),...] and annotated frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    phones = []
    h_frame, w_frame = frame.shape[:2]
    annotated = frame.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 2000 or area > 0.3*h_frame*w_frame:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        ratio = h/w if w>0 else 0
        # Phone shape: tall rectangle roughly 1.5–3× taller than wide
        if 1.4 < ratio < 3.5 and w > 30:
            phones.append((x,y,w,h))
            cv2.rectangle(annotated,(x,y),(x+w,y+h),(0,0,255),2)
            cv2.rectangle(annotated,(x,y-28),(x+w,y),(0,0,255),-1)
            cv2.putText(annotated,"📱 PHONE",(x+4,y-8),
                        cv2.FONT_HERSHEY_DUPLEX,0.55,(255,255,255),1)
    return phones, annotated

# ─────────────────────────────────────────────
# EMOTION DETECTION ENGINE
# ─────────────────────────────────────────────
EMOTION_LOG = 'logs/emotion_log.csv'

def setup_emotion_log():
    if not os.path.exists(EMOTION_LOG):
        pd.DataFrame(columns=['Name','Date','Time','Subject','Emotion','Engagement']).to_csv(EMOTION_LOG, index=False)

setup_emotion_log()

# Emotion scoring via facial geometry (no external model needed — landmark-based)
def detect_emotion_from_landmarks(landmarks: dict) -> str:
    """
    Estimates emotion using eye openness + mouth ratio from face_recognition landmarks.
    Returns one of: Happy, Surprised, Neutral, Tired, Sad
    """
    try:
        # Eye openness
        le = np.array(landmarks['left_eye'])
        re = np.array(landmarks['right_eye'])
        left_ear  = eye_aspect_ratio(le)
        right_ear = eye_aspect_ratio(re)
        avg_ear   = (left_ear + right_ear) / 2.0

        # Mouth openness ratio
        mouth = np.array(landmarks['bottom_lip'] + landmarks['top_lip'])
        mouth_h = abs(float(np.max(mouth[:,1])) - float(np.min(mouth[:,1])))
        mouth_w = abs(float(np.max(mouth[:,0])) - float(np.min(mouth[:,0])))
        mouth_ratio = mouth_h / mouth_w if mouth_w > 0 else 0

        # Eyebrow raise (surprise/happy proxy)
        lb = np.array(landmarks['left_eyebrow'])
        rb = np.array(landmarks['right_eyebrow'])
        brow_height = (float(np.mean(lb[:,1])) + float(np.mean(rb[:,1]))) / 2.0
        eye_height  = (float(np.mean(le[:,1]))  + float(np.mean(re[:,1])))  / 2.0
        brow_lift   = eye_height - brow_height   # larger = more raised

        # Decision rules
        if mouth_ratio > 0.35 and brow_lift > 18:
            return "Surprised 😲"
        elif mouth_ratio > 0.20 and avg_ear > 0.28:
            return "Happy 😄"
        elif avg_ear < 0.18:
            return "Tired 😴"
        elif mouth_ratio < 0.08 and brow_lift < 10:
            return "Sad 😢"
        else:
            return "Neutral 😐"
    except Exception:
        return "Neutral 😐"

EMOTION_COLORS = {
    "Happy 😄":     (0, 220, 100),
    "Surprised 😲": (0, 180, 255),
    "Neutral 😐":   (180, 180, 180),
    "Tired 😴":     (100, 100, 220),
    "Sad 😢":       (80, 80, 200),
}

ENGAGEMENT_MAP = {
    "Happy 😄":     "High",
    "Surprised 😲": "High",
    "Neutral 😐":   "Medium",
    "Tired 😴":     "Low",
    "Sad 😢":       "Low",
}

def log_emotion(name, subject, emotion):
    df = read_csv_safe(EMOTION_LOG, ['Name','Date','Time','Subject','Emotion','Engagement'])
    new = pd.DataFrame([{
        'Name': name, 'Date': datetime.now().strftime('%Y-%m-%d'),
        'Time': datetime.now().strftime('%H:%M:%S'),
        'Subject': subject, 'Emotion': emotion,
        'Engagement': ENGAGEMENT_MAP.get(emotion, 'Medium')
    }])
    pd.concat([df, new], ignore_index=True).to_csv(EMOTION_LOG, index=False)

# ─────────────────────────────────────────────
# PREDICTIVE ANALYTICS
# ─────────────────────────────────────────────
def predictive_risk(student_id: str, subject: str = None):
    """
    Multi-factor risk score (0–100).
    Factors: absence count, last 5 days streak, phone detections, reason log count.
    """
    student_id = str(student_id).strip()
    df_att = read_csv_safe(ATTENDANCE_FILE, ['ID','Date','Status','Subject'])
    df_reason = read_csv_safe(REASON_LOG, ['ID','Date','Reason'])
    df_phone = read_csv_safe(PHONE_LOG, ['Student','Count'])

    sub_att = df_att[df_att['ID']==student_id]
    if subject: sub_att = sub_att[sub_att['Subject']==subject]

    absent_count  = len(sub_att[sub_att['Status']=='Absent'])
    late_count    = len(sub_att[sub_att['Status']=='Late'])
    reason_count  = len(df_reason[df_reason['ID']==student_id])
    phone_count   = df_phone[df_phone['Student'].str.contains(student_id,na=False)]['Count'].sum() if not df_phone.empty else 0

    # Streak: how many of last 5 class days absent
    if not sub_att.empty:
        recent = sub_att.sort_values('Date',ascending=False).head(5)
        streak_absent = len(recent[recent['Status']=='Absent'])
    else:
        streak_absent = 0

    score = min(100, absent_count*10 + late_count*3 + streak_absent*8 + reason_count*4 + int(phone_count)*2)

    if score < 30:   level,color = "LOW RISK","#10b981"
    elif score < 60: level,color = "MODERATE RISK","#f59e0b"
    else:            level,color = "HIGH RISK","#ef4444"

    quota = get_quota(student_id, subject)
    return {
        'score': score, 'level': level, 'color': color,
        'absent': absent_count, 'late': late_count,
        'streak': streak_absent, 'quota': quota,
        'phone_alerts': int(phone_count),
        'reasons': reason_count,
    }

def fortune_teller_message(risk: dict) -> str:
    score = risk['score']
    quota = risk['quota']
    if score >= 70 or quota < 60:
        msgs = [
            "⚠️ CRITICAL: This student is on a trajectory toward academic disqualification.",
            "🔴 The pattern suggests chronic disengagement — intervention recommended immediately.",
            "❌ Projected outcome: FAIL if trend continues into next 2 weeks.",
        ]
    elif score >= 40 or quota < 75:
        msgs = [
            "🟡 Student shows inconsistent attendance — counseling session advised.",
            "⚡ Mid-range risk detected. Attendance quota borderline — monitor closely.",
            "📉 Pattern indicates sporadic engagement — may miss exam eligibility.",
        ]
    else:
        msgs = [
            "✅ Student on track — excellent attendance pattern predicted to continue.",
            "🌟 Low risk profile. No interventions required at this time.",
            "📈 Stellar trajectory — eligible for attendance awards.",
        ]
    return random.choice(msgs)

# ─────────────────────────────────────────────
# SIDEBAR  NAV
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.5rem 0 1rem;'>
        <div style='font-family:Orbitron,monospace;font-size:1.6rem;font-weight:900;
                    background:linear-gradient(90deg,#00e5ff,#7c3aed);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
            FaceON
        </div>
        <div style='color:#64748b;font-size:.7rem;font-family:Space Mono,monospace;margin-top:.3rem;'>
            AI ATTENDANCE SUITE v8.0
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.selectbox("Navigation", [
        "🏠  Dashboard",
        "📷  Live Attendance (Webcam)",
        "🖼️  Group Photo Attendance",
        "😊  Emotion Detection",
        "🔮  Fortune Teller & Predictive AI",
        "📊  Quota Teller",
        "📋  Attendance Records",
        "📱  Phone Detection Monitor",
        "✍️  Absence Reason Logger",
        "⚙️  Settings & Email Config",
    ])

    st.markdown("---")
    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:.65rem;color:#334155;text-align:center;'>
        Sri Hari Engineering College<br>© 2025 FaceON AI Suite
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: DASHBOARD
# ─────────────────────────────────────────────
if page == "🏠  Dashboard":
    st.markdown("""
    <div class='fo-header'>
        <h1>FaceON AI Suite</h1>
        <div class='tagline'>INTELLIGENT ATTENDANCE · PREDICTIVE ANALYTICS · REAL-TIME MONITORING</div>
    </div>""", unsafe_allow_html=True)

    stats = get_overall_stats()
    df_att = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Time','Status','Subject'])

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("👥 Unique Students", stats['total'])
    with c2: st.metric("✅ Present Records", stats['present'])
    with c3: st.metric("⏰ Late Records",    stats['late'])
    with c4: st.metric("❌ Absent Records",  stats['absent'])
    with c5: st.metric("📚 Subjects",        stats['subjects'])

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='fo-card'><h4>📅 Today's Attendance</h4>", unsafe_allow_html=True)
        today = datetime.now().strftime('%Y-%m-%d')
        today_df = df_att[df_att['Date']==today] if not df_att.empty else pd.DataFrame()
        if today_df.empty:
            st.info("No attendance recorded today yet.")
        else:
            st.markdown(f"<div style='color:#00e5ff;font-family:Orbitron,monospace;font-size:1.8rem;font-weight:900;'>{len(today_df)}</div><div style='color:#64748b;font-size:.8rem;'>entries logged today</div>", unsafe_allow_html=True)
            st.dataframe(today_df[['Name','Status','Subject','Time']].tail(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='fo-card'><h4>⚠️ At-Risk Students (Quota &lt; 75%)</h4>", unsafe_allow_html=True)
        if not df_att.empty:
            at_risk = []
            for sid in df_att['ID'].unique():
                q = get_quota(sid)
                if q < MANDATORY_QUOTA:
                    name_rows = df_att[df_att['ID']==sid]['Name']
                    name = name_rows.iloc[0] if not name_rows.empty else sid
                    at_risk.append({'ID':sid,'Name':name,'Quota':f"{q}%"})
            if at_risk:
                st.dataframe(pd.DataFrame(at_risk), use_container_width=True)
            else:
                st.success("✅ All students above 75% quota!")
        else:
            st.info("No data available.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Quick system status
    st.markdown("<div class='fo-card'><h4>🖥️ System Status</h4>", unsafe_allow_html=True)
    enc_exists = os.path.exists(ENCODINGS_FILE)
    s1,s2,s3,s4 = st.columns(4)
    with s1:
        st.markdown(f"<span class='badge {'badge-green' if enc_exists else 'badge-red'}'>{'✓ Encodings Loaded' if enc_exists else '✗ No Encodings'}</span>", unsafe_allow_html=True)
    with s2:
        st.markdown(f"<span class='badge badge-green'>✓ Attendance DB</span>", unsafe_allow_html=True)
    with s3:
        st.markdown(f"<span class='badge badge-blue'>⚡ GAN Enhancer Ready</span>", unsafe_allow_html=True)
    with s4:
        st.markdown(f"<span class='badge badge-yellow'>📱 Phone Detector Active</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: LIVE WEBCAM ATTENDANCE
# ─────────────────────────────────────────────
elif page == "📷  Live Attendance (Webcam)":
    st.markdown("<h2>📷 Live Webcam Attendance</h2>", unsafe_allow_html=True)
    st.markdown("<div class='fo-card'><p style='color:#64748b;font-size:.85rem;'>Real-time face recognition with blink liveness detection, phone alerts, and auto email notifications.</p></div>", unsafe_allow_html=True)

    known_enc, known_names = load_encodings()
    if known_enc is None:
        st.error("❌ `encodings.pickle` not found. Please run your `train_faces.py` script first.")
        st.stop()

    col1, col2 = st.columns([2,1])
    with col1:
        subject_name = st.text_input("Subject / Class Name", placeholder="e.g. Machine Learning")
    with col2:
        gan_mode    = st.checkbox("🔬 GAN Enhancement", value=True)
        phone_alert = st.checkbox("📱 Phone Detection", value=True)

    if not subject_name:
        st.warning("Please enter a subject name to begin.")
        st.stop()

    col_btn1, col_btn2 = st.columns(2)
    start_btn = col_btn1.button("▶ START SESSION")
    stop_btn  = col_btn2.button("⏹ STOP SESSION")

    if 'webcam_running' not in st.session_state:
        st.session_state.webcam_running = False
    if 'session_start'  not in st.session_state:
        st.session_state.session_start  = None
    if 'recognized_today' not in st.session_state:
        st.session_state.recognized_today = set()

    if start_btn:
        st.session_state.webcam_running = True
        st.session_state.session_start  = datetime.now()
        st.session_state.recognized_today = set()
    if stop_btn:
        st.session_state.webcam_running = False

    if st.session_state.webcam_running:
        video_placeholder = st.empty()
        log_placeholder   = st.empty()
        alert_placeholder = st.empty()

        import face_recognition as fr
        blink_counter = {}
        total_blinks  = {}

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Cannot open webcam. Check your camera permissions.")
            st.session_state.webcam_running = False
        else:
            while st.session_state.webcam_running:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame,1)

                if gan_mode:
                    frame = gan_enhance(frame)

                elapsed = (datetime.now()-st.session_state.session_start).total_seconds()/60
                status_window = "PRESENT" if elapsed<=PRESENT_LIMIT_MINS else ("LATE" if elapsed<=LATE_LIMIT_MINS else "CLOSED")
                color_map = {"PRESENT":(0,230,100),"LATE":(0,180,255),"CLOSED":(0,0,220)}
                win_color = color_map[status_window]

                # HUD
                cv2.rectangle(frame,(0,0),(frame.shape[1],44),(15,20,40),-1)
                cv2.putText(frame,f"FaceON AI | {subject_name} | {status_window} | {elapsed:.1f}m",(10,28),
                            cv2.FONT_HERSHEY_DUPLEX,0.6,(200,220,255),1)

                # Phone detection
                if phone_alert:
                    phones, frame = detect_phones_in_frame(frame)
                    if phones:
                        cv2.rectangle(frame,(0,frame.shape[0]-50),(frame.shape[1],frame.shape[0]),(0,0,180),-1)
                        cv2.putText(frame,f"⚠ {len(phones)} PHONE(S) DETECTED!",(10,frame.shape[0]-15),
                                    cv2.FONT_HERSHEY_DUPLEX,0.75,(255,255,255),2)
                        alert_placeholder.markdown(f"<div class='phone-alert'>📱 <b>{len(phones)} phone(s)</b> detected in frame at {datetime.now().strftime('%H:%M:%S')}</div>",
                                                   unsafe_allow_html=True)

                # Face recognition
                small = cv2.resize(frame,(0,0),fx=0.25,fy=0.25)
                if small.size>0:
                    rgb_small = cv2.cvtColor(small.astype(np.uint8),cv2.COLOR_BGR2RGB)
                    locs  = fr.face_locations(rgb_small)
                    encs  = fr.face_encodings(rgb_small,locs)

                    for enc,loc in zip(encs,locs):
                        dists   = fr.face_distance(known_enc,enc)
                        best    = int(np.argmin(dists))
                        name    = "Unknown"
                        lv_status = "Align"

                        if dists[best] < FACE_TOLERANCE:
                            name = known_names[best]

                        top,right,bottom,left = (v*4 for v in loc)

                        if name in st.session_state.recognized_today:
                            lv_status = "✓ Marked"
                            box_color = (0,200,80)
                        elif name != "Unknown":
                            if name not in blink_counter:
                                blink_counter[name] = 0
                                total_blinks[name]  = 0
                            lv_status = f"Blink {total_blinks[name]}/{TOTAL_BLINKS_REQ}"
                            box_color = (0,180,255)

                            # blink logic
                            pad = 10
                            t2,r2,b2,l2 = max(top-pad,0),min(right+pad,frame.shape[1]),min(bottom+pad,frame.shape[0]),max(left-pad,0)
                            crop = frame[t2:b2,l2:r2]
                            if crop.size>0:
                                rgb_crop = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
                                lmarks = fr.face_landmarks(rgb_crop)
                                if lmarks:
                                    lm = lmarks[0]
                                    ear = (eye_aspect_ratio(np.array(lm['left_eye']))+eye_aspect_ratio(np.array(lm['right_eye'])))/2.0
                                    if ear < EYE_AR_THRESH:
                                        blink_counter[name] += 1
                                    else:
                                        if blink_counter[name] >= EYE_AR_CONSEC_FRAMES:
                                            total_blinks[name] += 1
                                        blink_counter[name] = 0

                            if total_blinks[name] >= TOTAL_BLINKS_REQ and elapsed <= LATE_LIMIT_MINS:
                                att_status = "Present" if elapsed<=PRESENT_LIMIT_MINS else "Late"
                                new_entry = mark_attendance_db(name, att_status, subject_name)
                                st.session_state.recognized_today.add(name)
                                if new_entry:
                                    parts = name.split('_')
                                    sid = parts[0]; sname = parts[1] if len(parts)>1 else name
                                    email = STUDENT_EMAILS.get(sid)
                                    if email:
                                        quota = get_quota(sid, subject_name)
                                        send_email_bg(email,
                                            f"Attendance Marked — {sname}",
                                            f"Hello {sname},\n\nYour attendance for {subject_name} is recorded.\nStatus: {att_status}\nCurrent Quota: {quota}%\n\nFaceON AI Suite")
                                lv_status = "✓ Verified!"
                                box_color = (0,255,100)
                        else:
                            box_color = (200,200,0)

                        cv2.rectangle(frame,(left,top),(right,bottom),box_color,2)
                        cv2.rectangle(frame,(left,bottom-34),(right,bottom),box_color,-1)
                        cv2.putText(frame,name.split('_')[-1] if '_' in name else name,
                                    (left+5,bottom-8),cv2.FONT_HERSHEY_DUPLEX,0.7,(255,255,255),1)
                        cv2.rectangle(frame,(left,top-28),(right,top),box_color,-1)
                        cv2.putText(frame,lv_status,(left+5,top-8),cv2.FONT_HERSHEY_DUPLEX,0.55,(255,255,255),1)

                rgb_out = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb_out, channels="RGB", use_container_width=True)
                log_placeholder.markdown(f"<div style='color:#00e5ff;font-family:Space Mono,monospace;font-size:.8rem;'>✓ Marked today: <b>{len(st.session_state.recognized_today)}</b> students</div>", unsafe_allow_html=True)

                time.sleep(0.03)

            cap.release()
            st.success("Session ended.")

# ─────────────────────────────────────────────
# PAGE: GROUP PHOTO ATTENDANCE
# ─────────────────────────────────────────────
elif page == "🖼️  Group Photo Attendance":
    st.markdown("<h2>🖼️ Group Photo Attendance</h2>", unsafe_allow_html=True)
    st.markdown("<div class='fo-card'><p style='color:#64748b;font-size:.85rem;'>Upload a classroom photo — FaceON will identify all faces, apply GAN enhancement, and mark attendance instantly.</p></div>", unsafe_allow_html=True)

    known_enc, known_names = load_encodings()
    if known_enc is None:
        st.error("❌ `encodings.pickle` not found.")
        st.stop()

    subject = st.text_input("Subject Name", placeholder="e.g. Data Structures")
    col1,col2 = st.columns(2)
    with col1: use_gan  = st.checkbox("🔬 Apply GAN Enhancement",value=True)
    with col2: det_phone = st.checkbox("📱 Detect Phones in Photo",value=True)

    uploaded = st.file_uploader("Upload Group Photo", type=['jpg','jpeg','png'])

    if uploaded and subject:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col_orig, col_enh = st.columns(2)
        with col_orig:
            st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)

        if use_gan:
            frame = gan_enhance(frame)

        if det_phone:
            phones, frame = detect_phones_in_frame(frame)
            if phones:
                st.markdown(f"<div class='phone-alert'>📱 <b>{len(phones)} phone(s)</b> detected in group photo!</div>", unsafe_allow_html=True)

        import face_recognition as fr
        rgb = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_BGR2RGB)
        locs = fr.face_locations(rgb, model="hog")
        encs = fr.face_encodings(rgb, locs)

        results = []
        for enc,loc in zip(encs,locs):
            dists = fr.face_distance(known_enc, enc)
            best  = int(np.argmin(dists))
            if dists[best] < FACE_TOLERANCE:
                name = known_names[best]
                parts = name.split('_')
                sid   = parts[0]; sname = parts[1] if len(parts)>1 else name
                new   = mark_attendance_db(name,'Present',subject)
                quota = get_quota(sid,subject)
                color = (0,200,80) if quota>=75 else (0,0,200)
                results.append({'ID':sid,'Name':sname,'Status':'Present','Quota':f"{quota}%",'New':new})
                if new:
                    email = STUDENT_EMAILS.get(sid)
                    if email:
                        send_email_bg(email,f"Attendance — {sname}",
                            f"Hello {sname},\n\nGroup photo attendance recorded for {subject}.\nQuota: {quota}%\n\nFaceON AI Suite")
            else:
                name = "Unknown"; color = (200,200,0)
                results.append({'ID':'?','Name':'Unknown','Status':'—','Quota':'—','New':False})

            top,right,bottom,left = loc
            cv2.rectangle(frame,(left,top),(right,bottom),color,2)
            cv2.rectangle(frame,(left,top-28),(right,top),color,-1)
            disp = name.split('_')[-1] if '_' in name else name
            cv2.putText(frame,disp,(left+4,top-8),cv2.FONT_HERSHEY_DUPLEX,0.5,(255,255,255),1)

        with col_enh:
            st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB), caption="FaceON Annotated", use_container_width=True)

        st.markdown("---")
        st.markdown("<div class='fo-card'><h4>📋 Recognition Results</h4>", unsafe_allow_html=True)
        if results:
            df_res = pd.DataFrame(results)
            st.dataframe(df_res[['ID','Name','Status','Quota']], use_container_width=True)
            st.success(f"✅ {len([r for r in results if r['Name']!='Unknown'])} students identified. {len([r for r in results if r['New']])} new entries.")
        else:
            st.warning("No faces detected.")
        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: EMOTION DETECTION
# ─────────────────────────────────────────────
elif page == "😊  Emotion Detection":
    st.markdown("<h2>😊 Emotion Detection — Classroom Engagement Monitor</h2>", unsafe_allow_html=True)
    st.markdown("<div class='fo-card'><p style='color:#64748b;font-size:.85rem;'>FaceON reads facial landmarks in real-time to detect student emotions and measure classroom engagement levels — no external AI model required.</p></div>", unsafe_allow_html=True)

    import face_recognition as fr

    known_enc, known_names = load_encodings()
    if known_enc is None:
        st.error("❌ `encodings.pickle` not found.")
        st.stop()

    col1, col2 = st.columns([2,1])
    with col1:
        emo_subject = st.text_input("Subject Name (for logging)", placeholder="e.g. Deep Learning")
    with col2:
        log_emotions = st.checkbox("📝 Log emotions to file", value=True)
        use_gan_emo  = st.checkbox("🔬 GAN Enhancement", value=True)

    tab1, tab2, tab3 = st.tabs(["📷 Live Webcam", "🖼️ Upload Photo", "📊 Emotion Analytics"])

    # ── Tab 1: Live Webcam Emotion Scan
    with tab1:
        col_s, col_e = st.columns(2)
        start_emo = col_s.button("▶ START Emotion Scan")
        stop_emo  = col_e.button("⏹ STOP Emotion Scan")

        if 'emo_running' not in st.session_state: st.session_state.emo_running = False
        if start_emo: st.session_state.emo_running = True
        if stop_emo:  st.session_state.emo_running = False

        # Live emotion summary placeholders
        vid_ph   = st.empty()
        stats_ph = st.empty()

        if st.session_state.emo_running:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Cannot open webcam.")
                st.session_state.emo_running = False
            else:
                emotion_counts = {}
                frame_count = 0
                while st.session_state.emo_running:
                    ret, frame = cap.read()
                    if not ret: break
                    frame = cv2.flip(frame, 1)
                    if use_gan_emo: frame = gan_enhance(frame)

                    # HUD
                    cv2.rectangle(frame,(0,0),(frame.shape[1],40),(10,15,35),-1)
                    cv2.putText(frame,"FaceON — Emotion Monitor",
                                (10,26),cv2.FONT_HERSHEY_DUPLEX,0.65,(0,229,255),1)

                    small  = cv2.resize(frame,(0,0),fx=0.25,fy=0.25)
                    if small.size > 0:
                        rgb_s  = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_BGR2RGB)
                        locs   = fr.face_locations(rgb_s)
                        encs   = fr.face_encodings(rgb_s, locs)

                        for enc, loc in zip(encs, locs):
                            dists = fr.face_distance(known_enc, enc)
                            best  = int(np.argmin(dists))
                            name  = known_names[best] if dists[best] < FACE_TOLERANCE else "Unknown"
                            disp  = name.split('_')[-1] if '_' in name else name

                            top,right,bottom,left = (v*4 for v in loc)
                            pad = 8
                            t2 = max(top-pad,0); b2 = min(bottom+pad,frame.shape[0])
                            l2 = max(left-pad,0); r2 = min(right+pad,frame.shape[1])
                            crop = frame[t2:b2, l2:r2]

                            emotion = "Neutral 😐"
                            if crop.size > 0:
                                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                lmarks = fr.face_landmarks(rgb_crop)
                                if lmarks:
                                    emotion = detect_emotion_from_landmarks(lmarks[0])

                            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
                            eng = ENGAGEMENT_MAP.get(emotion, "Medium")
                            box_color = EMOTION_COLORS.get(emotion, (180,180,180))

                            # Draw boxes
                            cv2.rectangle(frame,(left,top),(right,bottom),box_color,2)
                            cv2.rectangle(frame,(left,bottom-34),(right,bottom),box_color,-1)
                            cv2.putText(frame, disp, (left+5,bottom-8),
                                        cv2.FONT_HERSHEY_DUPLEX,0.65,(255,255,255),1)
                            cv2.rectangle(frame,(left,top-52),(right,top),box_color,-1)
                            cv2.putText(frame, emotion.split()[0], (left+5,top-30),
                                        cv2.FONT_HERSHEY_DUPLEX,0.55,(255,255,255),1)
                            cv2.putText(frame, f"Eng:{eng}", (left+5,top-8),
                                        cv2.FONT_HERSHEY_DUPLEX,0.45,(255,255,255),1)

                            # Log every 30 frames
                            if log_emotions and emo_subject and frame_count % 30 == 0 and name != "Unknown":
                                log_emotion(disp, emo_subject, emotion)

                    frame_count += 1
                    vid_ph.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),
                                 channels="RGB", use_container_width=True)

                    # Live stats
                    if emotion_counts:
                        dominant = max(emotion_counts, key=emotion_counts.get)
                        stats_ph.markdown(f"""
                        <div class='fo-card'>
                            <div style='display:flex;gap:1rem;flex-wrap:wrap;'>
                                <div class='kpi'><div class='val' style='font-size:1.6rem;'>{dominant.split()[0]}</div><div class='lbl'>Dominant Emotion</div></div>
                                {''.join(f"<div class='kpi'><div class='val' style='font-size:1.2rem;color:#00e5ff;'>{v}</div><div class='lbl'>{k.split()[0]}</div></div>" for k,v in emotion_counts.items())}
                            </div>
                        </div>""", unsafe_allow_html=True)

                    time.sleep(0.04)
                cap.release()

    # ── Tab 2: Upload Photo
    with tab2:
        emo_photo = st.file_uploader("Upload Classroom Photo for Emotion Analysis", type=['jpg','jpeg','png'])
        if emo_photo:
            file_bytes = np.asarray(bytearray(emo_photo.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if use_gan_emo: img = gan_enhance(img)

            rgb = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)
            locs = fr.face_locations(rgb, model="hog")

            results = []
            annotated = img.copy()

            for loc in locs:
                top,right,bottom,left = loc
                pad = 8
                t2=max(top-pad,0); b2=min(bottom+pad,img.shape[0])
                l2=max(left-pad,0); r2=min(right+pad,img.shape[1])
                crop = rgb[t2:b2, l2:r2]
                emotion = "Neutral 😐"
                if crop.size > 0:
                    lmarks = fr.face_landmarks(crop)
                    if lmarks:
                        emotion = detect_emotion_from_landmarks(lmarks[0])
                eng = ENGAGEMENT_MAP.get(emotion,"Medium")
                color = EMOTION_COLORS.get(emotion,(180,180,180))
                results.append({'Emotion':emotion,'Engagement':eng})

                cv2.rectangle(annotated,(left,top),(right,bottom),color,2)
                cv2.rectangle(annotated,(left,top-45),(right,top),color,-1)
                cv2.putText(annotated,emotion.split()[0],(left+4,top-25),
                            cv2.FONT_HERSHEY_DUPLEX,0.55,(255,255,255),1)
                cv2.putText(annotated,f"Eng:{eng}",(left+4,top-6),
                            cv2.FONT_HERSHEY_DUPLEX,0.45,(255,255,255),1)

            col_o, col_a = st.columns(2)
            with col_o: st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB), caption="Enhanced", use_container_width=True)
            with col_a: st.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB), caption="Emotion Annotated", use_container_width=True)

            if results:
                df_emo_res = pd.DataFrame(results)
                st.markdown("<div class='fo-card'><h4>📋 Emotion Summary</h4>", unsafe_allow_html=True)
                emo_counts = df_emo_res['Emotion'].value_counts()
                eng_counts = df_emo_res['Engagement'].value_counts()

                c1,c2,c3 = st.columns(3)
                with c1: st.metric("😊 Most Common", emo_counts.index[0].split()[0] if len(emo_counts)>0 else "—")
                with c2:
                    high_eng = eng_counts.get('High',0)
                    total_f  = len(results)
                    st.metric("⚡ High Engagement", f"{round(high_eng/total_f*100)}%" if total_f>0 else "—")
                with c3: st.metric("👥 Faces Detected", len(results))
                st.dataframe(df_emo_res, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

    # ── Tab 3: Analytics
    with tab3:
        df_emo_log = read_csv_safe(EMOTION_LOG, ['Name','Date','Time','Subject','Emotion','Engagement'])
        if df_emo_log.empty:
            st.info("No emotion data logged yet. Run a live scan or photo scan with logging enabled.")
        else:
            st.markdown("<div class='fo-card'><h4>📊 Emotion Trends</h4>", unsafe_allow_html=True)
            subj_opts = ["All"] + safe_sorted(df_emo_log['Subject'])
            subj_sel  = st.selectbox("Filter by Subject", subj_opts, key="emo_subj")
            show_df   = df_emo_log if subj_sel=="All" else df_emo_log[df_emo_log['Subject']==subj_sel]

            col1,col2 = st.columns(2)
            with col1:
                st.markdown("**Emotion Distribution**")
                emo_dist = show_df['Emotion'].value_counts().reset_index()
                emo_dist.columns = ['Emotion','Count']
                st.bar_chart(emo_dist.set_index('Emotion'))
            with col2:
                st.markdown("**Engagement Levels**")
                eng_dist = show_df['Engagement'].value_counts().reset_index()
                eng_dist.columns = ['Engagement','Count']
                st.bar_chart(eng_dist.set_index('Engagement'))

            # Highlight low-engagement students
            low_eng = show_df[show_df['Engagement']=='Low']
            if not low_eng.empty:
                st.markdown(f"<div class='fo-card fo-card-warn'>⚠️ <b>{low_eng['Name'].nunique()} student(s)</b> show frequent low-engagement emotions (Tired/Sad). Consider intervention.</div>", unsafe_allow_html=True)
            st.dataframe(show_df.tail(50), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: FORTUNE TELLER & PREDICTIVE AI
# ─────────────────────────────────────────────
elif page == "🔮  Fortune Teller & Predictive AI":
    st.markdown("<h2>🔮 Fortune Teller — Predictive Analytics Engine</h2>", unsafe_allow_html=True)

    df_att = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Status','Subject'])
    all_ids = safe_sorted(df_att['ID']) if not df_att.empty else []
    subjects = safe_sorted(df_att['Subject']) if not df_att.empty else []

    col1,col2 = st.columns(2)
    with col1:
        student_id = st.selectbox("Select Student ID", [""] + all_ids)
    with col2:
        subject_sel = st.selectbox("Filter by Subject (optional)", ["All"] + subjects)

    if student_id:
        subj = subject_sel if subject_sel != "All" else None
        risk = predictive_risk(student_id, subj)
        fortune = fortune_teller_message(risk)

        st.markdown(f"""
        <div class='fo-card'>
            <h4>🔮 Oracle Prediction for {student_id}</h4>
            <p style='font-size:1.05rem;color:#e2e8f0;border-left:3px solid #7c3aed;padding-left:1rem;margin:1rem 0;'>{fortune}</p>
        </div>""", unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        ring_cls = "risk-low" if risk['score']<30 else ("risk-mid" if risk['score']<60 else "risk-high")
        with c1:
            st.markdown(f"""
            <div class='fo-card' style='text-align:center;'>
                <div class='risk-ring {ring_cls}'>
                    <div>
                        <div class='risk-val' style='color:{risk["color"]};'>{risk['score']}</div>
                        <div style='font-size:.65rem;color:#64748b;'>RISK SCORE</div>
                    </div>
                </div>
                <div style='margin-top:.8rem;font-size:.85rem;font-weight:700;color:{risk["color"]};'>{risk['level']}</div>
            </div>""", unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class='fo-card'>
                <div style='font-family:Space Mono,monospace;font-size:.72rem;color:#64748b;text-transform:uppercase;'>Attendance Breakdown</div>
                <div class='kpi-grid' style='margin-top:.8rem;'>
                    <div class='kpi'><div class='val' style='color:#10b981;font-size:1.4rem;'>{risk['absent']}</div><div class='lbl'>Absent</div></div>
                    <div class='kpi'><div class='val' style='color:#f59e0b;font-size:1.4rem;'>{risk['late']}</div><div class='lbl'>Late</div></div>
                    <div class='kpi'><div class='val' style='color:#ef4444;font-size:1.4rem;'>{risk['streak']}</div><div class='lbl'>Streak</div></div>
                </div>
            </div>""", unsafe_allow_html=True)

        with c3:
            st.markdown(f"""
            <div class='fo-card'>
                <div style='font-family:Space Mono,monospace;font-size:.72rem;color:#64748b;text-transform:uppercase;'>Other Signals</div>
                <div style='margin-top:.8rem;'>
                    <div>📱 Phone Alerts: <b style='color:#ef4444;'>{risk['phone_alerts']}</b></div>
                    <div style='margin-top:.4rem;'>📝 Logged Reasons: <b style='color:#f59e0b;'>{risk['reasons']}</b></div>
                    <div style='margin-top:.4rem;'>📊 Attendance Quota: <b style='color:{"#10b981" if risk["quota"]>=75 else "#ef4444"};'>{risk['quota']}%</b></div>
                </div>
            </div>""", unsafe_allow_html=True)

        # Trend chart if enough data
        stu_df = df_att[df_att['ID']==student_id].copy()
        if not stu_df.empty and len(stu_df)>1:
            st.markdown("<div class='fo-card'><h4>📈 Attendance Trend</h4>", unsafe_allow_html=True)
            stu_df['Date'] = pd.to_datetime(stu_df['Date'])
            stu_df = stu_df.sort_values('Date')
            stu_df['Present_Num'] = (stu_df['Status']=='Present').astype(int)
            trend = stu_df.groupby('Date')['Present_Num'].mean().reset_index()
            st.line_chart(trend.set_index('Date'))
            st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: QUOTA TELLER
# ─────────────────────────────────────────────
elif page == "📊  Quota Teller":
    st.markdown("<h2>📊 Quota Teller</h2>", unsafe_allow_html=True)

    df_att = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Status','Subject'])

    if df_att.empty:
        st.info("No attendance data yet.")
    else:
        subjects = ["All"] + safe_sorted(df_att['Subject'])
        subj_filter = st.selectbox("Filter by Subject", subjects)

        rows = []
        for sid in df_att['ID'].unique():
            name_row = df_att[df_att['ID']==sid]
            sname = name_row['Name'].iloc[0] if not name_row.empty else sid
            subj_df = df_att if subj_filter=="All" else df_att[df_att['Subject']==subj_filter]
            stu_subj = subj_df[subj_df['ID']==sid]
            total = stu_subj['Date'].nunique()
            attended = len(stu_subj[stu_subj['Status']=='Present'])
            if total == 0: continue
            quota = round(attended/total*100,1)
            rows.append({'ID':sid,'Name':sname,'Present':attended,'Total Classes':total,'Quota %':quota,
                         'Status':'✅ Safe' if quota>=75 else '❌ At Risk'})

        if rows:
            df_q = pd.DataFrame(rows).sort_values('Quota %')
            st.markdown("<div class='fo-card'>", unsafe_allow_html=True)
            for _,row in df_q.iterrows():
                q = row['Quota %']
                bar_color = "#10b981" if q>=75 else ("#f59e0b" if q>=60 else "#ef4444")
                badge_cls = "badge-green" if q>=75 else "badge-red"
                st.markdown(f"""
                <div style='margin:.5rem 0;padding:.6rem;background:#111d35;border-radius:8px;'>
                    <div style='display:flex;justify-content:space-between;align-items:center;'>
                        <div><b>{row['Name']}</b> <span style='color:#64748b;font-size:.8rem;'>({row['ID']})</span></div>
                        <div style='display:flex;gap:.5rem;align-items:center;'>
                            <span class='badge {badge_cls}'>{q}%</span>
                            <span style='font-size:.75rem;color:#64748b;'>{row['Present']}/{row['Total Classes']} classes</span>
                        </div>
                    </div>
                    <div class='quota-bar-wrap' style='margin-top:.4rem;'>
                        <div class='quota-bar-fill' style='width:{min(q,100)}%;background:{bar_color};'></div>
                    </div>
                </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            below = df_q[df_q['Quota %']<75]
            st.markdown(f"<div class='fo-card fo-card-danger'><b style='color:#ef4444;'>⚠️ {len(below)} student(s) below mandatory 75% quota</b></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: ATTENDANCE RECORDS
# ─────────────────────────────────────────────
elif page == "📋  Attendance Records":
    st.markdown("<h2>📋 Attendance Records</h2>", unsafe_allow_html=True)
    df = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Time','Status','Subject'])

    if df.empty:
        st.info("No records yet.")
    else:
        col1,col2,col3 = st.columns(3)
        with col1:
            date_filter = st.date_input("Filter Date", value=None)
        with col2:
            subj_opts = ["All"] + safe_sorted(df['Subject'])
            subj_filter = st.selectbox("Subject",subj_opts)
        with col3:
            status_filter = st.selectbox("Status",["All","Present","Late","Absent"])

        filtered = df.copy()
        if date_filter: filtered = filtered[filtered['Date']==str(date_filter)]
        if subj_filter!="All": filtered = filtered[filtered['Subject']==subj_filter]
        if status_filter!="All": filtered = filtered[filtered['Status']==status_filter]

        st.markdown(f"<div class='fo-card fo-card-success'><b style='color:#00e5ff;'>{len(filtered)}</b> records found</div>", unsafe_allow_html=True)
        st.dataframe(filtered, use_container_width=True)

        csv = filtered.to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Download CSV", csv, "attendance_export.csv", "text/csv")

# ─────────────────────────────────────────────
# PAGE: PHONE DETECTION MONITOR
# ─────────────────────────────────────────────
elif page == "📱  Phone Detection Monitor":
    st.markdown("<h2>📱 Phone Detection Monitor</h2>", unsafe_allow_html=True)
    st.markdown("<div class='fo-card'><p style='color:#64748b;'>Upload a photo to scan for mobile phone usage in the classroom.</p></div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload Classroom Photo", type=['jpg','jpeg','png'])
    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()),dtype=np.uint8)
        frame = cv2.imdecode(file_bytes,cv2.IMREAD_COLOR)
        phones,annotated = detect_phones_in_frame(frame)

        col1,col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
        with col2:
            st.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB), caption="Phone Detection Result", use_container_width=True)

        if phones:
            st.markdown(f"<div class='phone-alert'>📱 <b>{len(phones)} phone(s) detected</b> in this image. Consider issuing warnings.</div>", unsafe_allow_html=True)
            subject = st.text_input("Log this detection for subject")
            if subject and st.button("📝 Log Phone Detection"):
                df_phone = read_csv_safe(PHONE_LOG,['Student','Date','Time','Subject','Count'])
                new_row = pd.DataFrame([{'Student':'Unknown (Photo Scan)',
                                         'Date':datetime.now().strftime('%Y-%m-%d'),
                                         'Time':datetime.now().strftime('%H:%M:%S'),
                                         'Subject':subject,
                                         'Count':len(phones)}])
                pd.concat([df_phone,new_row],ignore_index=True).to_csv(PHONE_LOG,index=False)
                st.success(f"✅ Logged {len(phones)} phone detection(s) for {subject}")
        else:
            st.success("✅ No phones detected in this image.")

    st.markdown("---")
    st.markdown("<h4>📊 Phone Detection History</h4>", unsafe_allow_html=True)
    df_phone = read_csv_safe(PHONE_LOG,['Student','Date','Time','Subject','Count'])
    if not df_phone.empty:
        st.dataframe(df_phone, use_container_width=True)
    else:
        st.info("No phone detections logged yet.")

# ─────────────────────────────────────────────
# PAGE: ABSENCE REASON LOGGER
# ─────────────────────────────────────────────
elif page == "✍️  Absence Reason Logger":
    st.markdown("<h2>✍️ Absence Reason Logger</h2>", unsafe_allow_html=True)

    df_att = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Status','Subject'])
    df_reason = read_csv_safe(REASON_LOG,['ID','Name','Date','Reason','Risk_Score'])

    col1,col2 = st.columns(2)
    with col1:
        st.markdown("<div class='fo-card'><h4>📝 Log a New Absence Reason</h4>", unsafe_allow_html=True)
        all_ids = safe_sorted(df_att['ID']) if not df_att.empty else []
        sid = st.selectbox("Student ID", [""] + all_ids)
        reason = st.selectbox("Reason", ["Medical/Health","Family Emergency","Travel","Personal","Technical Issue","Other"])
        custom = st.text_area("Additional Details (optional)", height=80)
        log_date = st.date_input("Date of Absence", value=datetime.now())

        if sid and st.button("📥 Submit Reason"):
            risk = predictive_risk(sid)
            _name_rows = df_att[df_att['ID']==sid]['Name']
            sname = _name_rows.iloc[0] if not _name_rows.empty else sid
            new_row = pd.DataFrame([{
                'ID': sid, 'Name': sname,
                'Date': str(log_date),
                'Reason': f"{reason} — {custom}" if custom else reason,
                'Risk_Score': risk['score']
            }])
            pd.concat([df_reason,new_row],ignore_index=True).to_csv(REASON_LOG,index=False)
            st.success(f"✅ Reason logged for {sname}. Risk Score: {risk['score']}/100")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='fo-card'><h4>📋 Absence Reason History</h4>", unsafe_allow_html=True)
        if not df_reason.empty:
            filter_id = st.selectbox("Filter by Student", ["All"] + safe_sorted(df_reason['ID']))
            show = df_reason if filter_id=="All" else df_reason[df_reason['ID']==filter_id]
            for _,row in show.iterrows():
                risk_color = "#10b981" if row.get('Risk_Score',0)<30 else ("#f59e0b" if row.get('Risk_Score',0)<60 else "#ef4444")
                st.markdown(f"""
                <div style='background:#111d35;border-radius:8px;padding:.8rem;margin:.4rem 0;border-left:3px solid {risk_color};'>
                    <b>{row.get('Name',row['ID'])}</b> — <span style='color:#64748b;'>{row['Date']}</span><br>
                    <span style='font-size:.85rem;'>{row['Reason']}</span>
                    <span style='float:right;font-family:Space Mono,monospace;font-size:.7rem;color:{risk_color};'>Risk: {row.get('Risk_Score','?')}</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No reasons logged yet.")
        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: SETTINGS
# ─────────────────────────────────────────────
elif page == "⚙️  Settings & Email Config":
    st.markdown("<h2>⚙️ Settings & Email Configuration</h2>", unsafe_allow_html=True)

    st.markdown("<div class='fo-card'><h4>📧 Email Configuration</h4>", unsafe_allow_html=True)
    new_sender = st.text_input("Sender Email", value=EMAIL_SENDER)
    new_pass   = st.text_input("App Password", type="password", placeholder="Gmail App Password")

    if st.button("🔬 Test Email Connection"):
        try:
            ctx = ssl.create_default_context()
            with smtplib.SMTP_SSL('smtp.gmail.com',465,context=ctx) as s:
                s.login(new_sender, new_pass if new_pass else EMAIL_PASSWORD)
            st.success("✅ Email connection successful!")
        except Exception as e:
            st.error(f"❌ Connection failed: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='fo-card'><h4>👥 Student Email Database</h4>", unsafe_allow_html=True)
    df_emails = pd.DataFrame([{'Student ID':k,'Email':v} for k,v in STUDENT_EMAILS.items()])
    st.dataframe(df_emails, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='fo-card'><h4>🗄️ Database Management</h4>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        if st.button("⬇ Export All Attendance"):
            df = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Time','Status','Subject'])
            st.download_button("Download",df.to_csv(index=False).encode(),"attendance_full.csv","text/csv")
    with col2:
        if st.button("🗑️ Clear Today's Records"):
            df = read_csv_safe(ATTENDANCE_FILE,['ID','Name','Date','Time','Status','Subject'])
            today = datetime.now().strftime('%Y-%m-%d')
            df[df['Date']!=today].to_csv(ATTENDANCE_FILE,index=False)
            st.success("Today's records cleared.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='fo-card'><h4>🔧 Detection Thresholds</h4>", unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1: st.number_input("Blink Threshold (EAR)", value=EYE_AR_THRESH, step=0.01, format="%.2f")
    with c2: st.number_input("Blinks Required", value=TOTAL_BLINKS_REQ, step=1)
    with c3: st.number_input("Face Tolerance", value=FACE_TOLERANCE, step=0.01, format="%.2f")
    st.markdown("</div>", unsafe_allow_html=True)