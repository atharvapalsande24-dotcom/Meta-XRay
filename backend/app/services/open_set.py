def classify_confidence(confidence: float, threshold: float) -> str:
    return "KNOWN" if confidence >= threshold else "POTENTIAL UNKNOWN"
