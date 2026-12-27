"""
Real-Time Mood and Age Detection (multi-face)
Streamlit + streamlit-webrtc + OpenCV + DeepFace

Run with:  streamlit run app.py
"""

import threading
import time
from collections import deque

import av
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from deepface import DeepFace
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(page_title="Mood & Age Detector", page_icon="🎭", layout="wide")

MAX_FACES = 4

EMOTIONS = {
    # key: (label, emoji, hex color)
    "happy": ("Happy", "😄", "#FFD93D"),
    "sad": ("Sad", "😢", "#4D96FF"),
    "angry": ("Angry", "😠", "#FF4B4B"),
    "neutral": ("Neutral", "😐", "#B8C0CC"),
    "surprise": ("Surprised", "😲", "#FF9F45"),
    "fear": ("Fearful", "😨", "#9B72CF"),
    "disgust": ("Disgusted", "🤢", "#6BCB77"),
}

CSS = """
<style>
@keyframes gradientBG {
    0%   {background-position: 0% 50%;}
    50%  {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
.stApp {
    background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}
header[data-testid="stHeader"] {background: transparent;}
.title {
    text-align: center; color: white; font-size: 2.6rem; font-weight: 800;
    margin: 0; text-shadow: 0 2px 12px rgba(0,0,0,.25);
}
.subtitle {
    text-align: center; color: rgba(255,255,255,.9);
    margin: 4px 0 24px 0; font-size: 1.05rem;
}
.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 380px));
    justify-content: center; gap: 20px; margin-top: 16px;
}
.card {
    background: rgba(255,255,255,.18);
    backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.35);
    border-radius: 24px; padding: 22px 26px; color: white;
    box-shadow: 0 10px 40px rgba(0,0,0,.2);
}
.center {text-align: center;}
.who {
    text-align: center; font-size: .85rem; letter-spacing: 1.5px;
    text-transform: uppercase; opacity: .9; margin-bottom: 2px;
}
@keyframes bounce {
    0%, 100% {transform: translateY(0) scale(1);}
    50%      {transform: translateY(-20px) scale(1.12);}
}
.emoji {
    font-size: 76px; display: inline-block; line-height: 1.1;
    animation: bounce 1.2s ease-in-out infinite;
}
.emo-name {font-size: 1.9rem; font-weight: 800; margin-top: 4px;}
.emo-pct {font-size: 1.05rem; opacity: .95;}
.age-box {
    margin: 16px 0 8px 0; padding: 10px; border-radius: 16px;
    background: rgba(0,0,0,.18); text-align: center;
}
.age-label {font-size: .8rem; letter-spacing: 1px; text-transform: uppercase; opacity: .85;}
.age-num {font-size: 2.2rem; font-weight: 800;}
.row {display: flex; align-items: center; gap: 10px; margin: 7px 0; font-size: .92rem;}
.row .name {width: 88px;}
.row .pct {width: 54px; text-align: right; font-variant-numeric: tabular-nums;}
.track {flex: 1; height: 12px; background: rgba(255,255,255,.22); border-radius: 8px; overflow: hidden;}
@keyframes fill {from {width: var(--from);} to {width: var(--to);}}
.fill {height: 100%; border-radius: 8px; width: var(--to); animation: fill .6s ease-out;}
.msg {text-align: center; padding: 40px 10px; font-size: 1.15rem; max-width: 520px; margin: 16px auto 0 auto;}
.msg .big {font-size: 64px; display: block; margin-bottom: 8px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Video processor: face boxes every frame, DeepFace in a background thread
# --------------------------------------------------------------------------
class EmotionProcessor(VideoProcessorBase):
    ANALYZE_EVERY = 0.25  # seconds between emotion rounds
    AGE_EVERY = 1.5       # the age model is heavy, so it runs less often
    FORGET_AFTER = 2.0    # drop a person's result after this many seconds unseen

    def __init__(self):
        self.lock = threading.Lock()
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.busy = False
        self.ready = False
        self.error = None
        self.last_run = 0.0
        self.age_offset = 0  # manual age correction set from the sidebar
        self.last_age_run = 0.0
        self.age_spread = 1.0  # stretches the model's compressed age range
        self.results = {}    # slot -> result dict
        self.emo_hist = {}   # slot -> deque of score dicts
        self.age_hist = {}   # slot -> deque of ages
        self.last_seen = {}  # slot -> timestamp
        threading.Thread(target=self._warmup, daemon=True).start()

    def _warmup(self):
        """Load the models once so the first real frame is not slow."""
        try:
            DeepFace.analyze(
                np.zeros((224, 224, 3), dtype=np.uint8),
                actions=["emotion", "age"],
                detector_backend="skip",
                enforce_detection=False,
                silent=True,
            )
        except Exception as e:  # noqa: BLE001
            self.error = f"Model loading problem: {e}"
        finally:
            self.ready = True

    def _analyze_many(self, jobs):
        """jobs is a list of (slot, face_crop). Runs in a background thread."""
        try:
            for slot, crop, with_age in jobs:
                out = DeepFace.analyze(
                    crop,
                    actions=["emotion", "age"] if with_age else ["emotion"],
                    detector_backend="skip",
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(out, list):
                    out = out[0]
                scores = {k: float(out["emotion"].get(k, 0.0)) for k in EMOTIONS}
                with self.lock:
                    eh = self.emo_hist.setdefault(slot, deque(maxlen=3))
                    ah = self.age_hist.setdefault(slot, deque(maxlen=5))
                    eh.append(scores)
                    if with_age:
                        ah.append(float(out["age"]))
                    avg = {k: sum(h[k] for h in eh) / len(eh) for k in EMOTIONS}
                    top = max(avg, key=avg.get)
                    self.results[slot] = {
                        "emotion": top,
                        "confidence": avg[top],
                        "scores": avg,
                        "age": max(1, int(round(30 + (float(np.median(ah)) - 30)
                                                * self.age_spread)) + self.age_offset),
                    }
                    self.error = None
        except Exception as e:  # noqa: BLE001
            self.error = f"Analysis error: {e}"
        finally:
            self.busy = False

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)  # mirror view
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
        found = self.cascade.detectMultiScale(small, 1.2, 4, minSize=(40, 40))
        now = time.time()

        # Keep the biggest faces, then number them left to right
        faces = [tuple(int(v) * 2 for v in f) for f in found]
        faces.sort(key=lambda f: f[2] * f[3], reverse=True)
        faces = faces[:MAX_FACES]
        faces.sort(key=lambda f: f[0])

        due = self.ready and not self.busy and now - self.last_run > self.ANALYZE_EVERY
        age_due = now - self.last_age_run > self.AGE_EVERY
        jobs = []

        with self.lock:
            for i in range(len(faces)):
                self.last_seen[i] = now
            # Forget people who left the frame
            for slot in list(self.results):
                if now - self.last_seen.get(slot, 0.0) > self.FORGET_AFTER:
                    self.results.pop(slot, None)
                    self.emo_hist.pop(slot, None)
                    self.age_hist.pop(slot, None)
            results = dict(self.results)

        for i, (x, y, w, h) in enumerate(faces):
            if due:
                pad = int(0.05 * w)
                y0, y1 = max(y - pad, 0), min(y + h + pad, img.shape[0])
                x0, x1 = max(x - pad, 0), min(x + w + pad, img.shape[1])
                jobs.append((i, img[y0:y1, x0:x1].copy(),
                             age_due or not self.age_hist.get(i)))

            res = results.get(i)
            color = (80, 200, 120)
            label = f"P{i + 1} analyzing..."
            if res:
                hexc = EMOTIONS[res["emotion"]][2].lstrip("#")
                r, g, b = (int(hexc[j:j + 2], 16) for j in (0, 2, 4))
                color = (b, g, r)  # BGR
                label = (f"P{i + 1} {EMOTIONS[res['emotion']][0]} "
                         f"{res['confidence']:.0f}% | Age {res['age']}")
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
            cv2.putText(img, label, (x, max(y - 12, 24)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, color, 2, cv2.LINE_AA)

        if jobs:
            self.busy = True
            self.last_run = now
            if age_due:
                self.last_age_run = now
            threading.Thread(target=self._analyze_many, args=(jobs,), daemon=True).start()

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def get_state(self):
        with self.lock:
            return {
                "results": dict(sorted(self.results.items())),
                "ready": self.ready,
                "error": self.error,
            }


# --------------------------------------------------------------------------
# HTML helpers
# --------------------------------------------------------------------------
def message_card(emoji, text):
    return f'<div class="card msg"><span class="big">{emoji}</span>{text}</div>'


def person_card(slot, res, prev_scores, show_title):
    label, emoji, color = EMOTIONS[res["emotion"]]
    delay = -(time.time() % 1.2)  # keeps the bounce smooth between refreshes
    title = f'<div class="who">Person {slot + 1}</div>' if show_title else ""
    rows = []
    for key, score in sorted(res["scores"].items(), key=lambda kv: kv[1], reverse=True):
        lbl, _, col = EMOTIONS[key]
        prev = prev_scores.get(key, 0.0)
        rows.append(
            f'<div class="row"><span class="name">{lbl}</span>'
            f'<div class="track"><div class="fill" '
            f'style="--from:{prev:.1f}%;--to:{score:.1f}%;background:{col}"></div></div>'
            f'<span class="pct">{score:.1f}%</span></div>'
        )
    return (
        '<div class="card">'
        f'{title}'
        '<div class="center">'
        f'<div class="emoji" style="animation-delay:{delay:.2f}s">{emoji}</div>'
        f'<div class="emo-name" style="color:{color}">{label}</div>'
        f'<div class="emo-pct">{res["confidence"]:.1f}% confidence</div>'
        '</div>'
        '<div class="age-box"><div class="age-label">Estimated age (&plusmn; 5 yrs)</div>'
        f'<div class="age-num">{res["age"]} <span style="font-size:1rem">years</span></div></div>'
        + "".join(rows)
        + "</div>"
    )


def cards_html(results, prev_all):
    show_title = len(results) > 1
    cards = "".join(
        person_card(slot, res, prev_all.get(slot, {}), show_title)
        for slot, res in results.items()
    )
    return f'<div class="grid">{cards}</div>'


def confetti_html(color):
    return f"""
<script src="https://cdnjs.cloudflare.com/ajax/libs/canvas-confetti/1.9.2/confetti.browser.min.js"></script>
<script>
/* {time.time()} */
try {{
  const p = window.parent, d = p.document;
  let c = d.getElementById('confetti-canvas');
  if (!c) {{
    c = d.createElement('canvas');
    c.id = 'confetti-canvas';
    c.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:99999;';
    d.body.appendChild(c);
  }}
  c.width = p.innerWidth; c.height = p.innerHeight;
  const fire = confetti.create(c, {{resize: false, useWorker: false}});
  const colors = ['{color}', '#ffffff', '#FFD93D', '#FF6B9D', '#4D96FF'];
  fire({{particleCount: 90, angle: 60, spread: 70, origin: {{x: 0, y: 0.7}}, colors: colors}});
  fire({{particleCount: 90, angle: 120, spread: 70, origin: {{x: 1, y: 0.7}}, colors: colors}});
  fire({{particleCount: 60, spread: 100, origin: {{x: 0.5, y: 0.5}}, colors: colors}});
}} catch (e) {{ console.log(e); }}
</script>
"""


# --------------------------------------------------------------------------
# Page layout
# --------------------------------------------------------------------------
st.markdown('<p class="title">🎭 Mood &amp; Age Detector</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Real-time emotion and age detection for up to '
    f"{MAX_FACES} people at once</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    show_confetti = st.checkbox("Confetti on new emotion", value=True)
    age_offset = st.slider("Age correction (years)", -20, 20, 0)
    age_spread = st.slider("Age spread", 1.0, 3.0, 1.0, 0.1)
    st.caption(
        f"Detects up to {MAX_FACES} faces. People are numbered left to right. "
        "More faces means slightly slower updates on a CPU. "
        "Age is an estimate and can be off by several years."
    )

_, mid, _ = st.columns([1, 3, 1])
with mid:
    ctx = webrtc_streamer(
        key="mood-age",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        video_processor_factory=EmotionProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

card_slot = st.empty()
confetti_slot = st.empty()

card_slot.markdown(
    message_card("📷", "Click <b>START</b> to turn on your camera."),
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Live update loop
# --------------------------------------------------------------------------
prev_all = {}
last_emo = {}

while ctx.state.playing:
    proc = ctx.video_processor
    if proc is None:
        time.sleep(0.2)
        continue

    proc.age_offset = age_offset
    proc.age_spread = age_spread
    state = proc.get_state()
    results = state["results"]

    if results:
        card_slot.markdown(cards_html(results, prev_all), unsafe_allow_html=True)

        changed = [
            s for s, r in results.items()
            if r["confidence"] >= 40 and last_emo.get(s) != r["emotion"]
        ]
        if show_confetti and changed:
            with confetti_slot:
                components.html(
                    confetti_html(EMOTIONS[results[changed[0]]["emotion"]][2]), height=0
                )

        prev_all = {s: r["scores"] for s, r in results.items()}
        last_emo = {s: r["emotion"] for s, r in results.items()}
    else:
        prev_all, last_emo = {}, {}
        if state["error"]:
            card_slot.markdown(message_card("⚠️", state["error"]), unsafe_allow_html=True)
        elif not state["ready"]:
            card_slot.markdown(
                message_card("⏳", "Loading AI models. The first run can take a minute."),
                unsafe_allow_html=True,
            )
        else:
            card_slot.markdown(
                message_card("🔍", "Looking for a face. Look at the camera."),
                unsafe_allow_html=True,
            )

    time.sleep(0.35)