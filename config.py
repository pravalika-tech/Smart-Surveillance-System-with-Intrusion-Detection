"""
Configuration settings for Smart Surveillance System
"""
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Storage Paths
SNAPSHOT_DIR = os.path.join(BASE_DIR, 'static', 'snapshots')
UPLOAD_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATABASE_PATH = os.path.join(BASE_DIR, 'surveillance.db')

# Ensure required directories exist
for folder in [SNAPSHOT_DIR, UPLOAD_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

# Default Detection & Intrusion Parameters
DEFAULT_CONFIDENCE = 0.50
DEFAULT_NMS_THRESHOLD = 0.40
DEFAULT_COOLDOWN_SECONDS = 4.0  # seconds between auto-snapshot logs for the same intrusion

# Server Configuration
SERVER_HOST = '0.0.0.0'
SERVER_PORT = 5000
DEBUG_MODE = False
