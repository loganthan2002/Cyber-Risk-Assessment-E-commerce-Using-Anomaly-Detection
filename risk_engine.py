def compute_risk(anomaly_score, recon_error):
    risk_score = (0.6 * anomaly_score) + (0.4 * recon_error)

    if risk_score < 0.45:
        return "LOW RISK"
    elif risk_score < 0.75:
        return "MEDIUM RISK"
    else:
        return "HIGH RISK"
