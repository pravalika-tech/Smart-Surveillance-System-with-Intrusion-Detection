"""
Flask Application for Smart Surveillance System with Intrusion Detection
"""
import os
import time
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import config
import database
from detector import engine

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = config.UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB max video upload
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_frames():
    """Generator function that yields MJPEG video frames continuously."""
    while True:
        try:
            frame_bytes, _ = engine.process_frame()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.033)  # ~30 FPS throttle
        except Exception as e:
            print(f"[Streaming Error] {e}")
            time.sleep(0.1)

# ----------------- Web UI Routes -----------------

@app.route('/')
def index():
    """Renders the Modern Security Operations Center (SOC) Dashboard."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """MJPEG Live Streaming Endpoint."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/snapshots/<filename>')
def serve_snapshot(filename):
    """Serve recorded snapshot images."""
    return send_from_directory(config.SNAPSHOT_DIR, filename)

# ----------------- REST API Endpoints -----------------

@app.route('/api/status', methods=['GET'])
def get_status():
    """Returns real-time engine telemetry, intrusion status, and FPS."""
    return jsonify({
        "success": True,
        "data": engine.get_status()
    })

@app.route('/api/source', methods=['POST'])
def switch_source():
    """Switches input between 'webcam', 'demo', and 'upload'."""
    data = request.get_json() or {}
    source_type = data.get('source', 'demo')
    
    if source_type not in ['webcam', 'demo', 'upload']:
        return jsonify({"success": False, "message": "Invalid source type"}), 400

    video_path = None
    if source_type == 'upload':
        filename = data.get('filename')
        if filename:
            video_path = os.path.join(config.UPLOAD_DIR, secure_filename(filename))

    engine.set_source(source_type, video_path)
    return jsonify({
        "success": True,
        "message": f"Source switched to {engine.source_type}",
        "active_source": engine.source_type
    })

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Handles surveillance video file uploads."""
    if 'video' not in request.files:
        return jsonify({"success": False, "message": "No file uploaded"}), 400
        
    file = request.files['video']
    if file.filename == '':
        return jsonify({"success": False, "message": "No file selected"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        save_path = os.path.join(config.UPLOAD_DIR, filename)
        file.save(save_path)
        
        # Switch source to the uploaded video
        engine.set_source("upload", save_path)
        
        return jsonify({
            "success": True,
            "message": f"Video '{filename}' uploaded and active",
            "filename": filename
        })

    return jsonify({"success": False, "message": "Unsupported file format. Please upload MP4, AVI, or MOV."}), 400

@app.route('/api/zone', methods=['POST'])
def update_zone():
    """Updates the polygon coordinates of the intrusion zone."""
    data = request.get_json() or {}
    points = data.get('polygon', [])
    
    if len(points) < 3:
        return jsonify({"success": False, "message": "Intrusion zone polygon requires at least 3 points"}), 400

    # Ensure points are tuples/lists of float (x, y) between 0.0 and 1.0
    valid_points = []
    for pt in points:
        try:
            x = float(pt[0])
            y = float(pt[1])
            x = max(0.0, min(1.0, x))
            y = max(0.0, min(1.0, y))
            valid_points.append((x, y))
        except (ValueError, IndexError):
            continue

    if len(valid_points) >= 3:
        engine.set_zone(valid_points)
        return jsonify({"success": True, "message": "Intrusion zone updated successfully", "polygon": valid_points})
    
    return jsonify({"success": False, "message": "Invalid polygon coordinates"}), 400

@app.route('/api/arm', methods=['POST'])
def toggle_arm():
    """Arms or disarms the intrusion alarm detection."""
    data = request.get_json() or {}
    if 'arm' in data:
        engine.is_armed = bool(data['arm'])
    else:
        engine.is_armed = not engine.is_armed

    state_str = "ARMED" if engine.is_armed else "DISARMED"
    return jsonify({
        "success": True,
        "is_armed": engine.is_armed,
        "message": f"System {state_str}"
    })

@app.route('/api/settings', methods=['POST'])
def update_settings():
    """Updates detection sensitivity and alert cooldown parameters."""
    data = request.get_json() or {}
    
    if 'confidence' in data:
        conf = float(data['confidence'])
        engine.confidence_threshold = max(0.1, min(0.99, conf))

    if 'cooldown' in data:
        cd = float(data['cooldown'])
        engine.cooldown_seconds = max(1.0, min(60.0, cd))

    return jsonify({
        "success": True,
        "confidence_threshold": engine.confidence_threshold,
        "cooldown_seconds": engine.cooldown_seconds,
        "message": "Settings updated"
    })

@app.route('/api/capture', methods=['POST'])
def manual_capture():
    """Triggers an instantaneous manual snapshot."""
    try:
        _, display_frame = engine.process_frame()
        filename = engine.capture_snapshot(display_frame, alert_type="MANUAL_CAPTURE", confidence=1.0)
        return jsonify({
            "success": True,
            "message": "Snapshot saved successfully",
            "snapshot_filename": filename,
            "url": f"/snapshots/{filename}"
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/api/events', methods=['GET'])
def get_events():
    """Returns event history log with pagination and optional severity filter."""
    limit = request.args.get('limit', default=20, type=int)
    offset = request.args.get('offset', default=0, type=int)
    severity = request.args.get('severity', default=None, type=str)
    
    data = database.get_events(limit=limit, offset=offset, severity_filter=severity)
    return jsonify({"success": True, "data": data})

@app.route('/api/events/<int:event_id>', methods=['DELETE'])
def delete_event(event_id):
    """Deletes a specific incident event record and its associated snapshot."""
    database.delete_event(event_id)
    return jsonify({"success": True, "message": f"Event #{event_id} deleted"})

@app.route('/api/events/clear', methods=['POST'])
def clear_events():
    """Clears all historical events from the database."""
    database.clear_all_events()
    return jsonify({"success": True, "message": "All events cleared"})

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Returns top-level metrics for dashboard stat cards."""
    stats = database.get_stats()
    return jsonify({"success": True, "data": stats})

if __name__ == '__main__':
    print("=" * 60)
    print("  SMART SURVEILLANCE SYSTEM WITH INTRUSION DETECTION")
    print("  Author: Advanced Vision Lab")
    print(f"  Local Access: http://127.0.0.1:{config.SERVER_PORT}")
    print(f"  Network Access: http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    print("=" * 60)
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=config.DEBUG_MODE, threaded=True)
