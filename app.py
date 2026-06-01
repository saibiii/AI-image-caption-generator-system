"""
app.py
Step 6 - Flask Web Interface for Image Caption Generator

HOW TO RUN:
  pip install flask
  python app.py
  Then open browser: http://localhost:5000
"""

import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
import base64
from io import BytesIO

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.models import Model as KerasModel

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

OUTPUT_DIR = "processed_data"
MODELS_DIR = "saved_models"

print("Loading models and vocabulary...")

with open(os.path.join(OUTPUT_DIR, "word2idx.pkl"), "rb") as f:
    word2idx = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "idx2word.pkl"), "rb") as f:
    idx2word = pickle.load(f)
with open(os.path.join(OUTPUT_DIR, "max_length.pkl"), "rb") as f:
    max_length = pickle.load(f)

caption_model = load_model(os.path.join(MODELS_DIR, "best_model.keras"))
base_model     = InceptionV3(weights='imagenet')
extractor      = KerasModel(inputs=base_model.input, outputs=base_model.layers[-2].output)

print("All models loaded! Starting server...")


def extract_features(image_bytes):
    from PIL import Image
    img = Image.open(BytesIO(image_bytes)).convert('RGB')
    img = img.resize((299, 299))
    img = np.array(img, dtype=np.float32)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feature = extractor.predict(img, verbose=0)
    return feature.flatten().reshape(1, -1)


def generate_caption(feature):
    start_idx = word2idx.get('<start>', 2)
    end_idx   = word2idx.get('<end>', 3)
    unk_idx   = word2idx.get('<unk>', 1)
    beam_width = 3
    beams      = [([start_idx], 0.0)]
    completed  = []

    for _ in range(max_length):
        new_beams = []
        for seq, score in beams:
            padded = seq + [0] * (max_length - len(seq))
            padded = np.array(padded[:max_length]).reshape(1, -1)
            preds  = caption_model.predict([feature, padded], verbose=0)[0]
            preds  = np.clip(preds, 1e-9, None)
            top_idxs = np.argsort(preds)[-beam_width:]
            for idx in top_idxs:
                new_seq   = seq + [int(idx)]
                new_score = score + np.log(preds[idx])
                if idx == end_idx:
                    completed.append((new_seq, new_score))
                else:
                    new_beams.append((new_seq, new_score))
        if not new_beams:
            break
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_width]

    all_candidates = completed if completed else beams
    all_candidates.sort(key=lambda x: x[1] / max(len(x[0]), 1), reverse=True)
    best_seq = all_candidates[0][0]

    words = []
    for idx in best_seq:
        word = idx2word.get(idx, '')
        if word in ('<start>', '<end>', '<pad>', '<unk>', ''):
            continue
        words.append(word)

    caption = ' '.join(words)
    if caption:
        caption = caption[0].upper() + caption[1:]
    return caption


HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VisionScript — AI Caption Generator</title>
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:       #080a0f;
    --surface:  #0e1118;
    --card:     #13161f;
    --border:   #1e2333;
    --accent:   #c8f03e;
    --accent2:  #3ef0c8;
    --text:     #e8eaf0;
    --muted:    #5a6180;
    --danger:   #ff4d6d;
  }

  html, body {
    min-height: 100vh;
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
    overflow-x: hidden;
  }

  /* Animated grid background */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(var(--border) 1px, transparent 1px),
      linear-gradient(90deg, var(--border) 1px, transparent 1px);
    background-size: 60px 60px;
    opacity: 0.4;
    z-index: 0;
    pointer-events: none;
  }

  /* Glow orbs */
  body::after {
    content: '';
    position: fixed;
    width: 600px; height: 600px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(200,240,62,0.06) 0%, transparent 70%);
    top: -200px; left: -200px;
    pointer-events: none;
    z-index: 0;
  }

  .orb2 {
    position: fixed;
    width: 500px; height: 500px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(62,240,200,0.05) 0%, transparent 70%);
    bottom: -150px; right: -150px;
    pointer-events: none;
    z-index: 0;
  }

  .wrapper {
    position: relative;
    z-index: 1;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 0 24px 80px;
  }

  /* HEADER */
  header {
    width: 100%;
    max-width: 1100px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 32px 0 0;
    margin-bottom: 80px;
  }

  .logo {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 28px;
    letter-spacing: 3px;
    color: var(--text);
  }

  .logo span { color: var(--accent); }

  .badge {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 6px 14px;
    border-radius: 100px;
  }

  /* HERO */
  .hero {
    text-align: center;
    margin-bottom: 70px;
    animation: fadeUp 0.8s ease both;
  }

  .hero-label {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 20px;
    display: block;
  }

  .hero h1 {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(64px, 10vw, 120px);
    line-height: 0.9;
    letter-spacing: 4px;
    margin-bottom: 24px;
  }

  .hero h1 .line2 {
    color: transparent;
    -webkit-text-stroke: 1px rgba(232,234,240,0.3);
  }

  .hero p {
    font-size: 16px;
    font-weight: 300;
    color: var(--muted);
    max-width: 460px;
    margin: 0 auto;
    line-height: 1.7;
  }

  /* MAIN CARD */
  .main-card {
    width: 100%;
    max-width: 860px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 24px;
    overflow: hidden;
    animation: fadeUp 0.8s 0.2s ease both;
    position: relative;
  }

  .main-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    opacity: 0.6;
  }

  .card-inner {
    padding: 48px;
  }

  /* UPLOAD ZONE */
  .upload-zone {
    border: 1.5px dashed var(--border);
    border-radius: 16px;
    padding: 60px 40px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    background: var(--surface);
  }

  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    background: rgba(200,240,62,0.03);
  }

  .upload-zone:hover .upload-icon {
    transform: translateY(-4px);
    color: var(--accent);
  }

  .upload-icon {
    font-size: 48px;
    margin-bottom: 16px;
    display: block;
    transition: all 0.3s ease;
    color: var(--muted);
  }

  .upload-zone h3 {
    font-size: 18px;
    font-weight: 400;
    margin-bottom: 8px;
    color: var(--text);
  }

  .upload-zone p {
    font-size: 13px;
    color: var(--muted);
    font-weight: 300;
  }

  .upload-zone p span {
    color: var(--accent);
    cursor: pointer;
  }

  .format-tags {
    display: flex;
    gap: 8px;
    justify-content: center;
    margin-top: 20px;
  }

  .format-tag {
    font-size: 10px;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 4px;
  }

  input[type="file"] { display: none; }

  /* PREVIEW AREA */
  .preview-area {
    display: none;
    margin-top: 32px;
    animation: fadeUp 0.5s ease both;
  }

  .preview-area.show { display: block; }

  .preview-container {
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    background: var(--surface);
    border: 1px solid var(--border);
  }

  .preview-img {
    width: 100%;
    max-height: 420px;
    object-fit: cover;
    display: block;
  }

  .preview-overlay {
    position: absolute;
    top: 16px; right: 16px;
    display: flex;
    gap: 8px;
  }

  .btn-remove {
    background: rgba(8,10,15,0.8);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 8px 16px;
    border-radius: 8px;
    font-size: 12px;
    cursor: pointer;
    font-family: 'DM Sans', sans-serif;
    transition: all 0.2s;
    backdrop-filter: blur(8px);
  }

  .btn-remove:hover { color: var(--danger); border-color: var(--danger); }

  /* GENERATE BUTTON */
  .btn-generate {
    width: 100%;
    margin-top: 24px;
    padding: 18px;
    background: var(--accent);
    color: #080a0f;
    border: none;
    border-radius: 12px;
    font-family: 'DM Sans', sans-serif;
    font-size: 15px;
    font-weight: 500;
    letter-spacing: 1px;
    cursor: pointer;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }

  .btn-generate::before {
    content: '';
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
    transform: translateX(-100%);
    transition: transform 0.5s ease;
  }

  .btn-generate:hover::before { transform: translateX(100%); }
  .btn-generate:hover { transform: translateY(-2px); box-shadow: 0 12px 40px rgba(200,240,62,0.25); }
  .btn-generate:active { transform: translateY(0); }
  .btn-generate:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

  /* LOADING STATE */
  .loading-bar {
    display: none;
    margin-top: 24px;
    height: 2px;
    background: var(--border);
    border-radius: 2px;
    overflow: hidden;
  }

  .loading-bar.show { display: block; }

  .loading-bar::after {
    content: '';
    display: block;
    height: 100%;
    width: 40%;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 2px;
    animation: loading 1.2s ease infinite;
  }

  .loading-text {
    display: none;
    text-align: center;
    margin-top: 16px;
    font-size: 13px;
    color: var(--muted);
    font-weight: 300;
    letter-spacing: 1px;
  }

  .loading-text.show { display: block; }

  /* RESULT */
  .result-card {
    display: none;
    margin-top: 32px;
    padding: 32px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    position: relative;
    overflow: hidden;
    animation: fadeUp 0.5s ease both;
  }

  .result-card.show { display: block; }

  .result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent2));
    border-radius: 4px 0 0 4px;
  }

  .result-label {
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent);
    font-weight: 500;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .result-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  .result-caption {
    font-size: 26px;
    font-weight: 300;
    line-height: 1.4;
    color: var(--text);
    font-style: italic;
    padding-left: 20px;
  }

  .result-caption::before {
    content: '"';
    font-family: 'Bebas Neue', sans-serif;
    font-size: 60px;
    color: var(--accent);
    opacity: 0.4;
    line-height: 0;
    vertical-align: -20px;
    margin-right: 4px;
  }

  .result-actions {
    display: flex;
    gap: 12px;
    margin-top: 24px;
  }

  .btn-copy {
    padding: 10px 20px;
    background: transparent;
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 8px;
    font-size: 12px;
    font-family: 'DM Sans', sans-serif;
    cursor: pointer;
    transition: all 0.2s;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .btn-copy:hover { border-color: var(--accent2); color: var(--accent2); }

  .btn-new {
    padding: 10px 20px;
    background: transparent;
    border: 1px solid var(--border);
    color: var(--muted);
    border-radius: 8px;
    font-size: 12px;
    font-family: 'DM Sans', sans-serif;
    cursor: pointer;
    transition: all 0.2s;
  }

  .btn-new:hover { border-color: var(--text); color: var(--text); }

  /* ERROR */
  .error-msg {
    display: none;
    margin-top: 16px;
    padding: 14px 20px;
    background: rgba(255,77,109,0.08);
    border: 1px solid rgba(255,77,109,0.3);
    border-radius: 10px;
    font-size: 13px;
    color: var(--danger);
  }
  .error-msg.show { display: block; }

  /* STATS BAR */
  .stats-bar {
    width: 100%;
    max-width: 860px;
    display: flex;
    gap: 1px;
    margin-top: 24px;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid var(--border);
    animation: fadeUp 0.8s 0.4s ease both;
  }

  .stat {
    flex: 1;
    background: var(--card);
    padding: 20px 24px;
    text-align: center;
  }

  .stat-number {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 32px;
    letter-spacing: 2px;
    color: var(--accent);
    display: block;
  }

  .stat-label {
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 4px;
    display: block;
  }

  /* FOOTER */
  footer {
    margin-top: 60px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
    letter-spacing: 1px;
    animation: fadeUp 0.8s 0.6s ease both;
  }

  footer span { color: var(--accent); }

  /* ANIMATIONS */
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(30px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  @keyframes loading {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(350%); }
  }

  /* SCROLLBAR */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>
<div class="orb2"></div>
<div class="wrapper">

  <header>
    <div class="logo">Vision<span>Script</span></div>
    <div class="badge">AI Powered · CNN + LSTM</div>
  </header>

  <div class="hero">
    <span class="hero-label">Deep Learning Image Captioning</span>
    <h1>
      SEE THE<br>
      <span class="line2">UNSEEN</span>
    </h1>
    <p>Upload any image and watch our neural network describe what it sees — trained on 8,000 images with InceptionV3 + LSTM architecture.</p>
  </div>

  <div class="main-card">
    <div class="card-inner">

      <div class="upload-zone" id="uploadZone">
        <span class="upload-icon">⬆</span>
        <h3>Drop your image here</h3>
        <p>or <span onclick="document.getElementById('fileInput').click()">browse to upload</span></p>
        <div class="format-tags">
          <span class="format-tag">JPG</span>
          <span class="format-tag">PNG</span>
          <span class="format-tag">WEBP</span>
        </div>
        <input type="file" id="fileInput" accept="image/*">
      </div>

      <div class="preview-area" id="previewArea">
        <div class="preview-container">
          <img id="previewImg" class="preview-img" src="" alt="Preview">
          <div class="preview-overlay">
            <button class="btn-remove" onclick="resetAll()">✕ Remove</button>
          </div>
        </div>
        <button class="btn-generate" id="generateBtn" onclick="generateCaption()">
          Generate Caption
        </button>
      </div>

      <div class="loading-bar" id="loadingBar"></div>
      <div class="loading-text" id="loadingText">Analyzing image with neural network...</div>

      <div class="result-card" id="resultCard">
        <div class="result-label">Generated Caption</div>
        <div class="result-caption" id="captionText"></div>
        <div class="result-actions">
          <button class="btn-copy" onclick="copyCaption()">⎘ Copy Caption</button>
          <button class="btn-new" onclick="resetAll()">↺ Try Another</button>
        </div>
      </div>

      <div class="error-msg" id="errorMsg"></div>
    </div>
  </div>

  <div class="stats-bar">
    <div class="stat">
      <span class="stat-number">8K</span>
      <span class="stat-label">Training Images</span>
    </div>
    <div class="stat">
      <span class="stat-number">2986</span>
      <span class="stat-label">Vocabulary Size</span>
    </div>
    <div class="stat">
      <span class="stat-number">2.6M</span>
      <span class="stat-label">Parameters</span>
    </div>
    <div class="stat">
      <span class="stat-number">CNN</span>
      <span class="stat-label">InceptionV3</span>
    </div>
    <div class="stat">
      <span class="stat-number">LSTM</span>
      <span class="stat-label">Language Model</span>
    </div>
  </div>

  <footer>
    Built with <span>TensorFlow</span> · Flickr8k Dataset · CNN + LSTM Architecture
  </footer>

</div>

<script>
  const uploadZone  = document.getElementById('uploadZone');
  const fileInput   = document.getElementById('fileInput');
  const previewArea = document.getElementById('previewArea');
  const previewImg  = document.getElementById('previewImg');
  const generateBtn = document.getElementById('generateBtn');
  const loadingBar  = document.getElementById('loadingBar');
  const loadingText = document.getElementById('loadingText');
  const resultCard  = document.getElementById('resultCard');
  const captionText = document.getElementById('captionText');
  const errorMsg    = document.getElementById('errorMsg');

  let currentFile = null;

  uploadZone.addEventListener('click', () => fileInput.click());

  uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });

  uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
  });

  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) handleFile(file);
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
  });

  function handleFile(file) {
    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewArea.classList.add('show');
      uploadZone.style.display = 'none';
      resultCard.classList.remove('show');
      errorMsg.classList.remove('show');
    };
    reader.readAsDataURL(file);
  }

  async function generateCaption() {
    if (!currentFile) return;

    generateBtn.disabled = true;
    generateBtn.textContent = 'Analyzing...';
    loadingBar.classList.add('show');
    loadingText.classList.add('show');
    resultCard.classList.remove('show');
    errorMsg.classList.remove('show');

    const formData = new FormData();
    formData.append('image', currentFile);

    try {
      const response = await fetch('/predict', { method: 'POST', body: formData });
      const data     = await response.json();

      if (data.caption) {
        captionText.textContent = data.caption;
        resultCard.classList.add('show');
      } else {
        showError(data.error || 'Something went wrong. Please try again.');
      }
    } catch (err) {
      showError('Could not connect to server. Make sure the app is running.');
    } finally {
      generateBtn.disabled = false;
      generateBtn.textContent = 'Generate Caption';
      loadingBar.classList.remove('show');
      loadingText.classList.remove('show');
    }
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.classList.add('show');
  }

  function resetAll() {
    currentFile = null;
    fileInput.value = '';
    previewImg.src = '';
    previewArea.classList.remove('show');
    uploadZone.style.display = 'block';
    resultCard.classList.remove('show');
    errorMsg.classList.remove('show');
    loadingBar.classList.remove('show');
    loadingText.classList.remove('show');
  }

  function copyCaption() {
    navigator.clipboard.writeText(captionText.textContent).then(() => {
      const btn = document.querySelector('.btn-copy');
      btn.textContent = '✓ Copied!';
      setTimeout(() => btn.textContent = '⎘ Copy Caption', 2000);
    });
  }
</script>
</body>
</html>'''


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'})

        file    = request.files['image']
        img_bytes = file.read()
        feature   = extract_features(img_bytes)
        caption   = generate_caption(feature)

        if not caption:
            return jsonify({'error': 'Could not generate caption'})

        return jsonify({'caption': caption})

    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    print("\n" + "="*55)
    print("  VisionScript - AI Caption Generator")
    print("  Open your browser at: http://localhost:5000")
    print("="*55 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
# C:\Users\Sohaib\AppData\Local\Programs\Python\Python311\python.exe app.py
# http://localhost:5000