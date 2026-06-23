import sqlite3

def init_db():
    conn = sqlite3.connect("fraud_logs.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fraud_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_amount REAL,
            anomaly_score REAL,
            reconstruction_error REAL,
            risk_level TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
