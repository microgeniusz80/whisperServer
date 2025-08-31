# whisper_server.py
import os
import tempfile
from flask import Flask, request, jsonify, Response
from faster_whisper import WhisperModel

# ===== Whisper (faster-whisper) settings =====
MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")          # tiny|base|small|medium|large-v3
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")              # "cpu" or "cuda"
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")      # "int8", "int8_float16", "float16", ...

model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload cap

HTML_PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Whisper Uploader + Recorder</title>
  <style>
    body { font-family: system-ui, Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 16px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
    .card { border: 1px solid #ddd; padding: 16px; border-radius: 12px; }
    .row { margin: 8px 0; }
    button { padding: 10px 14px; border: 0; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    input[type="file"] { padding: 6px; }
    label { display: block; margin: 6px 0; }
    #out { white-space: pre-wrap; background: #fafafa; padding: 12px; border-radius: 8px; border: 1px solid #eee; min-height: 120px; }
    audio { width: 100%; margin-top: 8px; }
    .pill { display:inline-block; background:#eef; border:1px solid #dde; border-radius: 999px; padding: 2px 8px; font-size: 12px; }
  </style>
</head>
<body>
  <h1>Whisper: Upload or Record → Transcribe</h1>
  <div class="grid">
    <!-- Upload card -->
    <div class="card">
      <h2>Upload audio</h2>
      <form id="upload-form">
        <label>Audio file (mp3/wav/m4a): <input type="file" name="audio" accept=".mp3,.wav,.m4a" required></label>
        <div class="row">
          <label>Language (optional, e.g. <span class="pill">ms</span>): <input type="text" name="lang" placeholder="auto-detect"></label>
          <label>Task:
            <select name="task">
              <option value="transcribe">Transcribe</option>
              <option value="translate">Translate to English</option>
            </select>
          </label>
          <label><input type="checkbox" name="vad" checked> VAD filter</label>
        </div>
        <button type="submit">Transcribe Upload</button>
      </form>
    </div>

    <!-- Recorder card -->
    <div class="card">
      <h2>Record audio</h2>
      <div class="row">
        <button id="btn-start">Start</button>
        <button id="btn-stop" disabled>Stop</button>
        <button id="btn-transcribe" disabled>Transcribe Recording</button>
      </div>
      <div class="row">
        <label>Language (optional): <input type="text" id="rec-lang" placeholder="auto-detect"></label>
        <label>Task:
          <select id="rec-task">
            <option value="transcribe">Transcribe</option>
            <option value="translate">Translate to English</option>
          </select>
        </label>
        <label><input type="checkbox" id="rec-vad" checked> VAD filter</label>
      </div>
      <div class="row">
        <audio id="player" controls></audio>
      </div>
    </div>
  </div>

  <h2>Result</h2>
  <div id="out">—</div>

  <script>
    // ===== Upload flow =====
    const uploadForm = document.getElementById('upload-form');
    const out = document.getElementById('out');

    uploadForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      out.textContent = 'Uploading & transcribing...';
      const fd = new FormData(uploadForm);
      fd.set('vad', uploadForm.querySelector('input[name="vad"]').checked ? 'true' : 'false');
      try {
        const res = await fetch('/transcribe', { method: 'POST', body: fd });
        const data = await res.json();
        renderResult(res, data);
      } catch (err) {
        out.textContent = 'Request failed: ' + err;
      }
    });

    // ===== Recorder flow =====
    let mediaRecorder = null;
    let chunks = [];
    let recordedBlob = null;

    const btnStart = document.getElementById('btn-start');
    const btnStop = document.getElementById('btn-stop');
    const btnTranscribe = document.getElementById('btn-transcribe');
    const player = document.getElementById('player');

    btnStart.addEventListener('click', async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        chunks = [];
        recordedBlob = null;
        mediaRecorder = new MediaRecorder(stream, { mimeType: pickMimeType() });
        mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
        mediaRecorder.onstop = () => {
          recordedBlob = new Blob(chunks, { type: mediaRecorder.mimeType });
          player.src = URL.createObjectURL(recordedBlob);
          btnTranscribe.disabled = false;
          // stop all tracks (release mic)
          stream.getTracks().forEach(t => t.stop());
        };
        mediaRecorder.start();
        btnStart.disabled = true;
        btnStop.disabled = false;
        btnTranscribe.disabled = true;
        out.textContent = 'Recording...';
      } catch (err) {
        out.textContent = 'Mic error: ' + err;
      }
    });

    btnStop.addEventListener('click', () => {
      if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        out.textContent = 'Recording stopped. You can play it or transcribe.';
      }
      btnStart.disabled = false;
      btnStop.disabled = true;
    });

    btnTranscribe.addEventListener('click', async () => {
      if (!recordedBlob) { out.textContent = 'No recording yet.'; return; }
      out.textContent = 'Transcribing recording...';
      const fd = new FormData();
      // Use .webm by default; backend accepts many formats (ffmpeg will decode)
      fd.append('audio', recordedBlob, 'recording.webm');
      fd.append('task', document.getElementById('rec-task').value);
      const lang = document.getElementById('rec-lang').value.trim();
      if (lang) fd.append('lang', lang);
      fd.append('vad', document.getElementById('rec-vad').checked ? 'true' : 'false');

      try {
        const res = await fetch('/transcribe', { method: 'POST', body: fd });
        const data = await res.json();
        renderResult(res, data);
      } catch (err) {
        out.textContent = 'Request failed: ' + err;
      }
    });

    function renderResult(res, data) {
      if (!res.ok) { out.textContent = 'Error: ' + (data.error || res.statusText); return; }
      let txt = '';
      txt += 'Language: ' + data.language + '\\n';
      txt += 'Duration: ' + data.duration + 's\\n\\n';
      txt += 'Full text:\\n' + data.text + '\\n\\n';
      txt += 'Segments:\\n';
      for (const s of data.segments) {
        txt += `[${s.start}→${s.end}] ${s.text}\\n`;
      }
      out.textContent = txt;
    }

    function pickMimeType() {
      // Prefer audio/webm;codecs=opus if supported; Safari may only support audio/mp4
      const candidates = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        'audio/mp4'
      ];
      for (const c of candidates) {
        if (MediaRecorder.isTypeSupported(c)) return c;
      }
      return ''; // let browser choose
    }
  </script>
</body>
</html>
"""

@app.get("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")

@app.post("/transcribe")
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "no 'audio' file provided"}), 400

    audio_file = request.files["audio"]
    if not audio_file.filename:
        return jsonify({"error": "empty filename"}), 400

    task = (request.form.get("task") or "transcribe").strip().lower()
    language = request.form.get("lang") or None
    vad = (request.form.get("vad") or "true").lower() == "true"

    # Save to a temp file; extension helps ffmpeg sniff container
    _, ext = os.path.splitext(audio_file.filename)
    if not ext:
        ext = ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        segments, info = model.transcribe(
            tmp_path,
            task=("translate" if task == "translate" else "transcribe"),
            language=language,
            vad_filter=vad,
            beam_size=1,        # fastest; increase for accuracy
            chunk_length=30,    # seconds
        )

        out_segments = [{
            "id": seg.id,
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text
        } for seg in segments]

        return jsonify({
            "language": info.language,
            "duration": round(info.duration, 2),
            "segments": out_segments,
            "text": " ".join(s["text"] for s in out_segments).strip()
        })
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

if __name__ == "__main__":
    # Dev run
    app.run(host="0.0.0.0", port=3000)
