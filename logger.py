import sqlite3

def log_transaction(amount, anomaly, recon, risk):
    conn = sqlite3.connect("fraud_logs.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO fraud_history
        (transaction_amount, anomaly_score, reconstruction_error, risk_level)
        VALUES (?, ?, ?, ?)
    """, (amount, anomaly, recon, risk))

    conn.commit()
    conn.close()
