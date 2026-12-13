"""
Comprehensive automated test suite for AegisGuard Smart Surveillance
"""
import sys
import os

print("[1] Testing module imports...")
import cv2
import flask
import numpy as np
import config
import database
from detector import engine
from app import app

print(f"    OpenCV Version: {cv2.__version__}")
print(f"    Flask Version: {flask.__version__}")
print(f"    NumPy Version: {np.__version__}")

print("[2] Testing database operations...")
database.init_db()
test_ev = database.log_event(
    event_type="TEST_BREACH",
    severity="CRITICAL",
    confidence=0.94,
    person_count=1,
    snapshot_filename=None,
    notes="Automated unit test"
)
print(f"    Inserted test event #{test_ev['id']}")
events_data = database.get_events(limit=5)
assert len(events_data['events']) >= 1, "Failed to retrieve events"
print(f"    Retrieved {len(events_data['events'])} events from database")

stats = database.get_stats()
print(f"    Stats: {stats}")

print("[3] Testing computer vision engine...")
print(f"    Active Model: {engine.model_name}")
frame_bytes, display_frame = engine.process_frame()
assert len(frame_bytes) > 500, "Frame encoding failed"
assert display_frame.shape[0] > 0 and display_frame.shape[1] > 0, "Invalid frame dimensions"
print(f"    Demo Frame shape: {display_frame.shape}, JPEG size: {len(frame_bytes)} bytes")

# Test custom zone update
test_poly = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
zone_res = engine.set_zone(test_poly)
assert zone_res is True, "Failed to update zone"
print("    Custom intrusion zone updated successfully")

# Test status
status = engine.get_status()
assert status['is_armed'] is True
print("    Engine status check passed")

print("[4] Testing Flask API endpoints via test client...")
client = app.test_client()

# GET /
res = client.get('/')
assert res.status_code == 200, f"GET / returned {res.status_code}"
assert b"AEGIS" in res.data, "Index page HTML missing brand name"
print("    GET / (Dashboard UI) -> 200 OK")

# GET /api/status
res = client.get('/api/status')
assert res.status_code == 200
assert res.json['success'] is True
print("    GET /api/status -> 200 OK")

# GET /api/events
res = client.get('/api/events')
assert res.status_code == 200
assert res.json['success'] is True
print(f"    GET /api/events -> 200 OK (returned {len(res.json['data']['events'])} records)")

# POST /api/source
res = client.post('/api/source', json={'source': 'demo'})
assert res.status_code == 200
print("    POST /api/source (demo) -> 200 OK")

# POST /api/arm
res = client.post('/api/arm', json={'arm': False})
assert res.status_code == 200
assert res.json['is_armed'] is False
res = client.post('/api/arm', json={'arm': True})
assert res.json['is_armed'] is True
print("    POST /api/arm (Arm/Disarm) -> 200 OK")

# POST /api/capture
res = client.post('/api/capture')
assert res.status_code == 200
assert res.json['success'] is True
snap_file = res.json['snapshot_filename']
print(f"    POST /api/capture -> 200 OK (Saved: {snap_file})")

# Verify snapshot file exists on disk
snap_path = os.path.join(config.SNAPSHOT_DIR, snap_file)
assert os.path.exists(snap_path), f"Snapshot file {snap_path} was not created"
print(f"    Snapshot file verified on disk: {snap_path} ({os.path.getsize(snap_path)} bytes)")

# GET snapshot file
res = client.get(f'/snapshots/{snap_file}')
assert res.status_code == 200
print(f"    GET /snapshots/{snap_file} -> 200 OK")

print("\n" + "=" * 50)
print("  ALL 4 TEST PHASES PASSED WITH ZERO ERRORS!")
print("=" * 50)
