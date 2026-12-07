import streamlit as st
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import tempfile, os, av, torch, html
import numpy as np

st.set_page_config(
    page_title="My first AI Project",
    page_icon="🎙️",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
      radial-gradient(ellipse at 8% 0%, #48318b55, transparent 35%),
      radial-gradient(ellipse at 95% 20%, #087eaa33, transparent 32%),
      linear-gradient(145deg,#080b18,#10162a 55%,#0a1020);
    color:#f4f4ff;
    font-family:'DM Sans',sans-serif;
}
.block-container {max-width:1120px;padding:2rem 2rem 5rem}
header {background:transparent!important}
footer {visibility:hidden}

.hero {
    position:relative;overflow:hidden;text-align:center;
    padding:58px 20px 48px;border-radius:28px;
    background:linear-gradient(130deg,#31236cdd,#172c59dd,#10465bdd);
    border:1px solid #a5b4fc35;
    box-shadow:0 25px 90px #0007,inset 0 1px #ffffff20;
    margin-bottom:35px;
}
.hero:before,.hero:after {
    content:"";position:absolute;border-radius:50%;
    filter:blur(2px);pointer-events:none;
}
.hero:before {
    width:220px;height:220px;background:#8b5cf633;
    top:-120px;left:-70px;
}
.hero:after {
    width:250px;height:250px;background:#22d3ee22;
    bottom:-160px;right:-50px;
}
.hero-icon {
    font-size:48px;margin-bottom:12px;
    filter:drop-shadow(0 0 20px #a78bfa);
}
.eyebrow {
    color:#c4b5fd;font-size:11px;font-weight:800;
    letter-spacing:4px;
}
.hero h1 {
    font-family:'Space Grotesk',sans-serif;
    font-size:clamp(36px,6vw,58px);
    font-weight:700;letter-spacing:-2px;margin:12px 0;
    background:linear-gradient(90deg,#fff,#c4b5fd,#67e8f9);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.hero p {color:#cbd5e1;font-size:16px;margin:0}
.wave {
    display:flex;justify-content:center;align-items:center;
    gap:5px;height:48px;margin-top:22px;
}
.wave span {
    width:4px;border-radius:10px;
    background:linear-gradient(#c4b5fd,#22d3ee);
    box-shadow:0 0 12px #818cf8;
}
.wave span:nth-child(1),.wave span:nth-child(9){height:12px}
.wave span:nth-child(2),.wave span:nth-child(8){height:22px}
.wave span:nth-child(3),.wave span:nth-child(7){height:32px}
.wave span:nth-child(4),.wave span:nth-child(6){height:42px}
.wave span:nth-child(5){height:48px}

.section-head {
    display:flex;align-items:center;gap:12px;
    margin:32px 0 15px;font-family:'Space Grotesk',sans-serif;
    font-size:21px;font-weight:700;color:#f1f5ff;
}
.section-head span {
    display:inline-flex;align-items:center;justify-content:center;
    width:34px;height:34px;border-radius:11px;
    background:linear-gradient(135deg,#7c3aed55,#0891b255);
    border:1px solid #a5b4fc33;
}
.upload-panel {
    padding:22px;border-radius:22px;
    background:linear-gradient(145deg,#1b2442dd,#121a30dd);
    border:1px solid #94a3b833;
    box-shadow:0 15px 45px #0004;
}
[data-testid="stFileUploader"] {
    background:#111b31;border:1px dashed #8b9ce877;
    border-radius:16px;padding:18px;
}
[data-testid="stAudio"] {width:100%}
.stButton button {
    min-height:54px;border:1px solid #c4b5fd55;
    border-radius:15px;color:white;font-weight:800;
    letter-spacing:.3px;
    background:linear-gradient(100deg,#7c3aed,#5b5be7,#087eaa);
    box-shadow:0 8px 30px #6366f155;
    transition:all .2s ease;
}
.stButton button:hover {
    border-color:#a5f3fc;
    box-shadow:0 10px 38px #818cf866;
    transform:translateY(-2px);
}
.stTextInput input {
    background:#101a30;color:#fff;
    border:1px solid #8394bc55;border-radius:12px;
    min-height:44px;
}
.stTextInput input:focus {
    border-color:#a78bfa;
    box-shadow:0 0 0 2px #8b5cf633;
}
.profile {
    padding:19px;border-radius:19px;
    background:linear-gradient(145deg,#27244e,#182c49);
    border:1px solid #a5b4fc35;
    box-shadow:0 12px 30px #0004;
}
.transcript-card {
    background:linear-gradient(120deg,#1c2743,#18243a);
    border:1px solid #94a3b82c;border-radius:17px;
    padding:19px 22px;margin:12px 0;
    box-shadow:0 8px 25px #0003;
}
.transcript-speaker {
    color:#c4b5fd;font-size:14px;font-weight:800;
}
.transcript-time {
    color:#8da5c8;font-size:11px;margin:6px 0 10px;
}
.transcript-text {color:#f1f5ff;font-size:15px;line-height:1.75}
.stDownloadButton button {
    width:100%;min-height:48px;border-radius:13px;
    background:#1c2945;color:#e0e7ff;
    border:1px solid #8b9ce855;font-weight:700;
}
.stDownloadButton button:hover {
    background:#30315c;color:white;border-color:#a78bfa;
}
div[data-testid="stAlert"] {border-radius:14px}
hr {border-color:#94a3b822}
small {color:#8191b3}
</style>

<div class="hero">
  <div class="hero-icon">🎙️</div>
  <div class="eyebrow">YOUR INTELLIGENT AUDIO WORKSPACE</div>
  <h1>My first AI project.</h1>
  <h1>S T T (Speech To Text)</h1>
  <p>Every voice has a story. Discover every word.</p>
  <div class="wave">
    <span></span><span></span><span></span><span></span>
    <span></span><span></span><span></span><span></span><span></span>
  </div>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_whisper():
    return WhisperModel("tiny", device="cpu", compute_type="int8")


@st.cache_resource
def load_diarizer():
    return Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1"
    )


def read_audio(path):
    chunks = []
    with av.open(path) as file:
        stream = file.streams.audio[0]
        resampler = av.AudioResampler(
            format="s16", layout="mono", rate=16000
        )
        for frame in file.decode(stream):
            chunks.extend(resampler.resample(frame))
        chunks.extend(resampler.resample(None))

    if not chunks:
        raise ValueError("No audio samples found.")

    data = np.concatenate(
        [frame.to_ndarray() for frame in chunks], axis=1
    )
    data = data.reshape(-1).astype(np.float32) / 32768
    return torch.from_numpy(data).unsqueeze(0)


def find_speaker(start, end, turns):
    matches = [
        (max(0, min(end, turn.end) - max(start, turn.start)), str(speaker))
        for turn, speaker in turns
    ]
    return max(matches, default=(0, "UNKNOWN"))[1]


def format_time(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


if "result" not in st.session_state:
    st.session_state.result = None

st.markdown(
    '<div class="section-head"><span>♫</span> Upload your recording</div>',
    unsafe_allow_html=True
)

audio = st.file_uploader(
    "Choose WAV, MP3, M4A or WEBM",
    type=["wav", "mp3", "m4a", "webm"]
)

if audio:
    file_key = (audio.name, audio.size)

    if st.session_state.get("file_key") != file_key:
        for speaker in st.session_state.get("old_speakers", []):
            st.session_state.pop(f"name_{speaker}", None)
        st.session_state.result = None
        st.session_state.file_key = file_key

    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    st.write(f"🎵 **{html.escape(audio.name)}**")
    st.audio(audio)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("✦  Analyze Audio & Identify Speakers", use_container_width=True):
        path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=os.path.splitext(audio.name)[1],
                delete=False
            ) as file:
                file.write(audio.getvalue())
                path = file.name

            with st.spinner("🎧 Transcribing your conversation..."):
                segments, _ = load_whisper().transcribe(
                    path, beam_size=5, word_timestamps=True
                )

                words, transcript = [], []

                for segment in segments:
                    transcript.append(segment.text.strip())

                    if segment.words:
                        words.extend([
                            {
                                "start": word.start,
                                "end": word.end,
                                "text": word.word
                            }
                            for word in segment.words
                        ])
                    else:
                        words.append({
                            "start": segment.start,
                            "end": segment.end,
                            "text": segment.text
                        })

            with st.spinner("👥 Identifying different speakers..."):
                result = load_diarizer()({
                    "waveform": read_audio(path),
                    "sample_rate": 16000
                })
                turns = list(result.speaker_diarization)

            grouped = []

            for word in words:
                speaker = find_speaker(
                    word["start"], word["end"], turns
                )

                if grouped and grouped[-1]["speaker"] == speaker:
                    grouped[-1]["text"] += word["text"]
                    grouped[-1]["end"] = word["end"]
                else:
                    grouped.append({
                        "speaker": speaker,
                        "start": word["start"],
                        "end": word["end"],
                        "text": word["text"]
                    })

            speakers = sorted({str(speaker) for _, speaker in turns})

            st.session_state.result = {
                "words": grouped,
                "transcript": " ".join(transcript),
                "speakers": speakers
            }
            st.session_state.old_speakers = speakers

            st.success("Your audio analysis is complete!")

        except Exception as error:
            st.error(f"Processing error: {error}")

        finally:
            if path and os.path.exists(path):
                os.remove(path)


if st.session_state.result:
    data = st.session_state.result

    st.markdown(
        '<div class="section-head"><span>✦</span> Complete transcript</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        st.write(data["transcript"] or "No speech was detected.")

    st.markdown(
        '<div class="section-head"><span>♙</span> Speaker profiles</div>',
        unsafe_allow_html=True
    )

    names = {}
    speakers = data["speakers"]

    if speakers:
        columns = st.columns(min(len(speakers), 3))

        for i, speaker in enumerate(speakers):
            key = f"name_{speaker}"

            if key not in st.session_state:
                st.session_state[key] = (
                    f"Speaker {speaker.split('_')[-1]}"
                    if speaker.startswith("SPEAKER_")
                    else speaker
                )

            with columns[i % len(columns)]:
                st.markdown(
                    f'<div class="profile"><div style="font-size:27px">🎤</div>'
                    f'<div style="color:#a5b4fc;font-size:11px;'
                    f'letter-spacing:2px;font-weight:800">{html.escape(speaker)}</div>'
                    f'<div style="color:#fff;font-weight:700;margin-top:5px">'
                    f'EDIT SPEAKER NAME</div></div>',
                    unsafe_allow_html=True
                )
                names[speaker] = st.text_input(
                    "Display name",
                    key=key,
                    label_visibility="collapsed"
                )
    else:
        st.info("No speakers were detected.")

    st.markdown(
        '<div class="section-head"><span>☷</span> Your conversation</div>',
        unsafe_allow_html=True
    )

    lines = []

    for item in data["words"]:
        name = names.get(item["speaker"], item["speaker"]).strip()
        name = name or item["speaker"]
        time = (
            f"{format_time(item['start'])} — "
            f"{format_time(item['end'])}"
        )

        st.markdown(f"""
        <div class="transcript-card">
          <div class="transcript-speaker">✦ &nbsp;{html.escape(name)}</div>
          <div class="transcript-time">◷ &nbsp;{time}</div>
          <div class="transcript-text">{html.escape(item['text'])}</div>
        </div>
        """, unsafe_allow_html=True)

        lines.append(f"{name} ({time})\n{item['text']}")

    st.markdown(
        '<div class="section-head"><span>↓</span> Export your work</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "↓  Speaker Transcript",
            "\n\n".join(lines),
            "speaker_transcript.txt",
            use_container_width=True
        )

    with col2:
        st.download_button(
            "↓  Complete Transcript",
            data["transcript"],
            "complete_transcript.txt",
            use_container_width=True
        )

st.markdown("---")
st.markdown(
    "<center><small>✦ VOICE STUDIO AI · Powered by Faster-Whisper & pyannote</small></center>",
    unsafe_allow_html=True
)
