
def calculate_risk(incoming, outgoing, rapid_inflow, total_received, total_sent):

    score = 0
    reasons = []

    if incoming >= 5:
        score += 25
        reasons.append("High incoming transaction count")

    if outgoing >= 3:
        score += 20
        reasons.append("High outgoing transaction count")

    if rapid_inflow:
        score += 25
        reasons.append("Rapid incoming transactions")

    if total_received > 0 and total_sent / total_received >= 0.8:
        score += 30
        reasons.append("High proportion of funds sent onward")

    return min(score, 100), reasons


def risk_level(score):

    if score >= 70:
        return "HOLD FOR REVIEW"

    elif score >= 40:
        return "STEP-UP VERIFICATION"

    else:
        return "ALLOW"
