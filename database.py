"""
SQLite Database module for Smart Surveillance Event History & Intrusion Logs
"""
import sqlite3
import os
from datetime import datetime
from config import DATABASE_PATH, SNAPSHOT_DIR

def get_db_connection():
    """Create a database connection with dict-like row factory."""
    conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            confidence REAL NOT NULL,
            person_count INTEGER NOT NULL,
            snapshot_filename TEXT,
            notes TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def log_event(event_type="INTRUSION", severity="HIGH", confidence=0.85, person_count=1, snapshot_filename=None, notes=""):
    """
    Log an intrusion or security event.
    Returns the inserted event id.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO events (timestamp, event_type, severity, confidence, person_count, snapshot_filename, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (now_str, event_type, severity, confidence, person_count, snapshot_filename, notes))
    conn.commit()
    event_id = cursor.lastrowid
    conn.close()
    return {
        "id": event_id,
        "timestamp": now_str,
        "event_type": event_type,
        "severity": severity,
        "confidence": round(confidence, 2),
        "person_count": person_count,
        "snapshot_filename": snapshot_filename,
        "notes": notes
    }

def get_events(limit=50, offset=0, severity_filter=None):
    """Retrieve event history ordered by timestamp descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if severity_filter and severity_filter.upper() != 'ALL':
        cursor.execute('''
            SELECT * FROM events
            WHERE severity = ?
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        ''', (severity_filter.upper(), limit, offset))
    else:
        cursor.execute('''
            SELECT * FROM events
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        ''', (limit, offset))
        
    rows = cursor.fetchall()
    
    # Get total count
    if severity_filter and severity_filter.upper() != 'ALL':
        cursor.execute('SELECT COUNT(*) FROM events WHERE severity = ?', (severity_filter.upper(),))
    else:
        cursor.execute('SELECT COUNT(*) FROM events')
    total = cursor.fetchone()[0]
    
    conn.close()
    
    events = [dict(row) for row in rows]
    return {
        "events": events,
        "total": total,
        "limit": limit,
        "offset": offset
    }

def delete_event(event_id):
    """Delete a single event and optionally remove its snapshot."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT snapshot_filename FROM events WHERE id = ?', (event_id,))
    row = cursor.fetchone()
    if row and row['snapshot_filename']:
        snap_path = os.path.join(SNAPSHOT_DIR, row['snapshot_filename'])
        if os.path.exists(snap_path):
            try:
                os.remove(snap_path)
            except Exception:
                pass
    cursor.execute('DELETE FROM events WHERE id = ?', (event_id,))
    conn.commit()
    conn.close()
    return True

def clear_all_events():
    """Clear all events and delete their snapshot files."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT snapshot_filename FROM events')
    rows = cursor.fetchall()
    for row in rows:
        if row['snapshot_filename']:
            snap_path = os.path.join(SNAPSHOT_DIR, row['snapshot_filename'])
            if os.path.exists(snap_path):
                try:
                    os.remove(snap_path)
                except Exception:
                    pass
    cursor.execute('DELETE FROM events')
    conn.commit()
    conn.close()
    return True

def get_stats():
    """Retrieve statistical summary for dashboard cards."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    today_str = datetime.now().strftime("%Y-%m-%d")
    
    cursor.execute('SELECT COUNT(*) FROM events')
    total_events = cursor.fetchone()[0]
    
    cursor.execute('SELECT COUNT(*) FROM events WHERE timestamp LIKE ?', (f"{today_str}%",))
    today_events = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM events WHERE severity = 'HIGH' OR severity = 'CRITICAL'")
    critical_events = cursor.fetchone()[0]
    
    conn.close()
    return {
        "total_events": total_events,
        "today_events": today_events,
        "critical_events": critical_events
    }

# Initialize on module import
init_db()
