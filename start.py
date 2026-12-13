"""
AegisGuard Self-Test and Server Launcher
Performs system diagnostic, verifies OpenCV and dependencies, and starts the server.
"""
import sys
import os
import subprocess

def check_python_version():
    print("[1/4] Checking Python version...")
    major, minor = sys.version_info[:2]
    if major < 3 or (major == 3 and minor < 8):
        print(f"[!] Error: Python 3.8+ required. Current version: {sys.version}")
        sys.exit(1)
    print(f"      Python {major}.{minor}.{sys.version_info.micro} detected. (OK)")

def check_and_install_dependencies():
    print("[2/4] Checking dependencies...")
    required = {
        'flask': 'flask',
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'werkzeug': 'werkzeug'
    }
    missing = []
    for mod, pkg in required.items():
        try:
            __import__(mod)
            print(f"      [OK] {pkg}")
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"\n[!] Missing packages detected: {', '.join(missing)}")
        print("    Attempting automatic installation via pip...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
            print("    Successfully installed missing packages! (OK)")
        except Exception as e:
            print(f"    Failed automatic installation: {e}")
            print(f"    Please manually run: pip install -r requirements.txt")
            sys.exit(1)

def run_self_test():
    print("[3/4] Running system diagnostics & self-test...")
    try:
        import config
        import database
        from detector import SurveillanceEngine

        # Test Database
        database.init_db()
        test_event = database.log_event(
            event_type="SYSTEM_SELF_TEST",
            severity="INFO",
            confidence=1.0,
            person_count=0,
            notes="Automated startup diagnostic check"
        )
        print(f"      [OK] SQLite Database operational (Test event #{test_event['id']} created)")

        # Test Engine & Demo Simulation
        test_engine = SurveillanceEngine()
        frame_bytes, display_frame = test_engine.process_frame()
        if len(frame_bytes) > 1000:
            print("      [OK] Computer Vision Engine operational (Demo CCTV generated successfully)")
            print(f"      [OK] Model Active: {test_engine.model_name}")
        else:
            raise Exception("Frame encoding failed")

    except Exception as e:
        print(f"[!] Diagnostic failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def start_server():
    print("[4/4] Starting AegisGuard Surveillance Server...")
    print("=" * 65)
    print("  AEGISGUARD | SMART SURVEILLANCE & INTRUSION DETECTION")
    print("  Status: All systems operational")
    print("  Access the Dashboard at: http://127.0.0.1:5000")
    print("  Press Ctrl+C to terminate the server")
    print("=" * 65)

    import app
    app.app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

if __name__ == '__main__':
    check_python_version()
    check_and_install_dependencies()
    run_self_test()
    start_server()
