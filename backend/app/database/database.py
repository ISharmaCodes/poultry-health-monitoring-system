import os
import sqlite3

BACKEND_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(__file__)
    )
)

DATABASE_PATH = os.path.join(
    BACKEND_DIR,
    "database",
    "poultry_monitoring.db"
)


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    os.makedirs(
        os.path.dirname(DATABASE_PATH),
        exist_ok=True
    )

    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            uncertainty REAL NOT NULL,
            temperature REAL NOT NULL,
            humidity REAL NOT NULL,
            ammonia REAL NOT NULL,
            environment_risk REAL NOT NULL,
            temporal_evidence REAL NOT NULL,
            alert_threshold REAL NOT NULL,
            alert_status INTEGER NOT NULL
        )
    """)

    connection.commit()
    connection.close()