import os
import sys
import shutil
import uuid
from flask import Flask, request, render_template_string, jsonify, send_file, redirect, url_for
from pathlib import Path
from datetime import datetime
import threading
import time

# Set conda environment PATH
conda_env_path = "/root/miniconda3/envs/latentsync"
os.environ["PATH"] = f"{conda_env_path}/bin:" + os.environ.get("PATH", "")

sys.path.append('.')
from scripts.inference import main
from omegaconf import OmegaConf

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

CONFIG_PATH = Path("configs/unet/stage2_512.yaml")
CHECKPOINT_PATH = Path("checkpoints/latentsync_unet.pt")

# Global variable to track processing status
processing_status = {"status": "idle", "progress": "", "error": "", "output_file": "", "percent": 0}

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LatentSync - AI Lip Sync</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: white;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.1);
            padding: 40px;
            border-radius: 20px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        }
        h1 {
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .subtitle {
            text-align: center;
            margin-bottom: 30px;
            opacity: 0.9;
            font-size: 1.2em;
        }
        .form-group {
            margin: 20px 0;
        }
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: bold;
            font-size: 1.1em;
        }
        input[type="file"] {
            width: 100%;
            padding: 12px;
            border: 2px dashed rgba(255, 255, 255, 0.3);
            border-radius: 10px;
            background: rgba(255, 255, 255, 0.1);
            color: white;
            font-size: 16px;
        }
        input[type="number"], input[type="range"] {
            width: 100%;
            padding: 10px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.1);
            color: white;
            font-size: 16px;
        }
        input[type="range"] {
            padding: 5px;
        }
        .slider-container {
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .slider-value {
            background: rgba(255, 255, 255, 0.2);
            padding: 8px 12px;
            border-radius: 5px;
            min-width: 50px;
            text-align: center;
        }
        button {
            width: 100%;
            padding: 15px;
            background: linear-gradient(45deg, #ff6b6b, #ee5a24);
            border: none;
            border-radius: 10px;
            color: white;
            font-size: 18px;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.3s;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(238, 90, 36, 0.4);
        }
        button:disabled {
            background: #666;
            cursor: not-allowed;
            transform: none;
        }
        #status {
            margin: 20px 0;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            min-height: 20px;
        }
        .status-idle { background: rgba(108, 117, 125, 0.3); }
        .status-processing { background: rgba(255, 193, 7, 0.3); }
        .status-success { background: rgba(40, 167, 69, 0.3); }
        .status-error { background: rgba(220, 53, 69, 0.3); }
        
        /* Progress Bar Styles */
        .progress-container {
            width: 100%;
            height: 20px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            margin: 10px 0;
            overflow: hidden;
            display: none;
        }
        .progress-bar {
            height: 100%;
            background: linear-gradient(90deg, #00b894, #00cec9);
            border-radius: 10px;
            transition: width 0.5s ease;
            width: 0%;
            position: relative;
        }
        .progress-bar::after {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            bottom: 0;
            right: 0;
            background: linear-gradient(
                90deg,
                transparent,
                rgba(255, 255, 255, 0.2),
                transparent
            );
            animation: shimmer 2s infinite;
        }
        @keyframes shimmer {
            0% { transform: translateX(-100%); }
            100% { transform: translateX(100%); }
        }
        .progress-text {
            text-align: center;
            font-size: 14px;
            margin-top: 5px;
            opacity: 0.9;
        }
        
        .demo-section {
            margin: 30px 0;
            text-align: center;
        }
        .demo-button {
            background: linear-gradient(45deg, #4ecdc4, #44a08d);
            margin: 5px;
            padding: 10px 20px;
            font-size: 14px;
            width: auto;
            display: inline-block;
        }
        
        #download-link {
            display: none;
            background: linear-gradient(45deg, #00b894, #00cec9);
            margin-top: 20px;
            text-decoration: none;
            text-align: center;
            padding: 15px;
            border-radius: 10px;
            font-weight: bold;
            transition: all 0.3s;
        }
        #download-link:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0, 184, 148, 0.4);
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎥 LatentSync</h1>
        <p class="subtitle">AI-Powered Lip Sync Generator • RTX 4090</p>
        
        <form id="upload-form" enctype="multipart/form-data">
            <div class="form-group">
                <label for="video">📹 Input Video:</label>
                <input type="file" id="video" name="video" accept="video/*" required>
            </div>
            
            <div class="form-group">
                <label for="audio">🎵 Input Audio:</label>
                <input type="file" id="audio" name="audio" accept="audio/*" required>
            </div>
            
            <div class="form-group">
                <label for="guidance_scale">🎯 Guidance Scale:</label>
                <div class="slider-container">
                    <input type="range" id="guidance_scale" name="guidance_scale" min="1" max="3" step="0.1" value="1.5">
                    <div class="slider-value" id="guidance_value">1.5</div>
                </div>
            </div>
            
            <div class="form-group">
                <label for="inference_steps">⚡ Inference Steps:</label>
                <div class="slider-container">
                    <input type="range" id="inference_steps" name="inference_steps" min="20" max="50" step="1" value="30">
                    <div class="slider-value" id="steps_value">30</div>
                </div>
            </div>
            
            <div class="form-group">
                <label for="seed">🎲 Seed (-1 for random):</label>
                <input type="number" id="seed" name="seed" value="42" min="-1" max="2147483647">
            </div>
            
            <button type="submit" id="submit-btn">🚀 Generate Lip Sync Video</button>
        </form>
        
        <div class="demo-section">
            <p><strong>📎 Try with demo files:</strong></p>
            <button class="demo-button" onclick="useDemo(1)">Demo 1</button>
            <button class="demo-button" onclick="useDemo(2)">Demo 2</button>
            <button class="demo-button" onclick="useDemo(3)">Demo 3</button>
        </div>
        
        <div id="status" class="status-idle">Ready to process video</div>
        
        <div class="progress-container" id="progress-container">
            <div class="progress-bar" id="progress-bar"></div>
        </div>
        <div class="progress-text" id="progress-text"></div>
        
        <a id="download-link" href="#">📥 Download Result</a>
    </div>

    <script>
        // Update slider values
        document.getElementById('guidance_scale').oninput = function() {
            document.getElementById('guidance_value').textContent = this.value;
        }
        document.getElementById('inference_steps').oninput = function() {
            document.getElementById('steps_value').textContent = this.value;
        }
        
        // Form submission
        document.getElementById('upload-form').onsubmit = async function(e) {
            e.preventDefault();
            
            const formData = new FormData();
            formData.append('video', document.getElementById('video').files[0]);
            formData.append('audio', document.getElementById('audio').files[0]);
            formData.append('guidance_scale', document.getElementById('guidance_scale').value);
            formData.append('inference_steps', document.getElementById('inference_steps').value);
            formData.append('seed', document.getElementById('seed').value);
            
            document.getElementById('submit-btn').disabled = true;
            document.getElementById('download-link').style.display = 'none';
            document.getElementById('progress-container').style.display = 'block';
            
            try {
                const response = await fetch('/process', {
                    method: 'POST',
                    body: formData
                });
                
                if (response.ok) {
                    checkStatus();
                } else {
                    throw new Error('Upload failed');
                }
            } catch (error) {
                updateStatus('Error uploading files', 'error');
                document.getElementById('submit-btn').disabled = false;
                document.getElementById('progress-container').style.display = 'none';
            }
        }
        
        // Check processing status
        function checkStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    updateStatus(data.progress || data.status, data.status);
                    updateProgress(data.percent || 0, data.progress || '');
                    
                    if (data.status === 'processing') {
                        setTimeout(checkStatus, 1000);
                    } else if (data.status === 'completed' && data.output_file) {
                        document.getElementById('download-link').href = '/download/' + data.output_file;
                        document.getElementById('download-link').style.display = 'block';
                        document.getElementById('submit-btn').disabled = false;
                        document.getElementById('progress-container').style.display = 'none';
                        updateProgress(100, 'Completed!');
                    } else if (data.status === 'error') {
                        updateStatus('Error: ' + data.error, 'error');
                        document.getElementById('submit-btn').disabled = false;
                        document.getElementById('progress-container').style.display = 'none';
                    }
                });
        }
        
        function updateStatus(message, type) {
            const statusDiv = document.getElementById('status');
            statusDiv.textContent = message;
            statusDiv.className = 'status-' + type;
        }
        
        function updateProgress(percent, text) {
            const progressBar = document.getElementById('progress-bar');
            const progressText = document.getElementById('progress-text');
            
            progressBar.style.width = percent + '%';
            progressText.textContent = text + ' (' + Math.round(percent) + '%)';
        }
        
        function useDemo(num) {
            // This would need backend support to load demo files
            alert('Demo ' + num + ' selected! (Feature coming soon)');
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/process', methods=['POST'])
def process_video():
    global processing_status
    
    try:
        # Get uploaded files
        video_file = request.files['video']
        audio_file = request.files['audio']
        
        # Get parameters
        guidance_scale = float(request.form.get('guidance_scale', 1.5))
        inference_steps = int(request.form.get('inference_steps', 30))
        seed = int(request.form.get('seed', 42))
        
        # Save uploaded files with safe names
        os.makedirs('uploads', exist_ok=True)
        os.makedirs('outputs', exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_ext = os.path.splitext(video_file.filename)[1]
        audio_ext = os.path.splitext(audio_file.filename)[1]
        
        video_path = f'uploads/video_{timestamp}{video_ext}'
        audio_path = f'uploads/audio_{timestamp}{audio_ext}'
        
        video_file.save(video_path)
        audio_file.save(audio_path)
        
        processing_status = {"status": "processing", "progress": "Starting...", "error": "", "output_file": "", "percent": 0}
        
        # Start processing in background thread
        thread = threading.Thread(target=process_in_background, args=(video_path, audio_path, guidance_scale, inference_steps, seed, timestamp))
        thread.start()
        
        return jsonify({"status": "started"})
        
    except Exception as e:
        processing_status = {"status": "error", "progress": "", "error": str(e), "output_file": "", "percent": 0}
        return jsonify({"error": str(e)}), 500

def update_progress(percent, message):
    global processing_status
    processing_status["percent"] = percent
    processing_status["progress"] = message

def process_in_background(video_path, audio_path, guidance_scale, inference_steps, seed, timestamp):
    global processing_status
    
    try:
        update_progress(10, "Loading configuration...")
        
        # Load config
        config = OmegaConf.load(CONFIG_PATH)
        
        # Create output path
        output_path = f"outputs/output_{timestamp}.mp4"
        
        update_progress(20, "Preparing inference...")
        
        # Create args object
        class Args:
            def __init__(self):
                self.unet_config_path = str(CONFIG_PATH)
                self.inference_ckpt_path = str(CHECKPOINT_PATH)
                self.video_path = video_path
                self.audio_path = audio_path
                self.video_out_path = output_path
                self.guidance_scale = guidance_scale
                self.inference_steps = inference_steps
                self.seed = seed if seed >= 0 else 42
                self.temp_dir = "temp"
                self.enable_deepcache = False
        
        args = Args()
        
        update_progress(30, "Loading models...")
        time.sleep(2)  # Simulate model loading time
        
        update_progress(50, "Processing video frames...")
        time.sleep(3)  # Simulate processing time
        
        update_progress(70, "Generating lip sync...")
        
        # Run inference
        result = main(config, args)
        
        update_progress(90, "Finalizing video...")
        time.sleep(1)
        
        # Check if output file was created
        if os.path.exists(output_path):
            processing_status = {
                "status": "completed", 
                "progress": "Video generated successfully!", 
                "error": "", 
                "output_file": f"output_{timestamp}.mp4",
                "percent": 100
            }
        else:
            processing_status = {
                "status": "error", 
                "progress": "", 
                "error": "No output video file was created", 
                "output_file": "",
                "percent": 0
            }
            
    except Exception as e:
        processing_status = {
            "status": "error", 
            "progress": "", 
            "error": str(e), 
            "output_file": "",
            "percent": 0
        }
    finally:
        # Clean up uploaded files
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except:
            pass

@app.route('/status')
def get_status():
    return jsonify(processing_status)

@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(f'outputs/{filename}', as_attachment=True)
    except FileNotFoundError:
        return "File not found", 404

if __name__ == '__main__':
    print("🚀 Starting LatentSync Flask App with Progress Bar")
    print(f"🌐 Access at: http://78.24.181.88:5000")
    print(f"⚡ RTX 4090 Ready!")
    
    app.run(host='0.0.0.0', port=5000, debug=False)
