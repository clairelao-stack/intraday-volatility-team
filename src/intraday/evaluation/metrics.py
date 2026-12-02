"""Small log-scale metric reference; E extends to the full research suite."""
import math

def log_metrics(actual, predicted, baseline):
    if not actual or not (len(actual)==len(predicted)==len(baseline)):
        raise ValueError("nonempty equal-length vectors required")
    if not all(math.isfinite(x) for vector in (actual,predicted,baseline) for x in vector):
        raise ValueError("finite values required")
    sse = sum((a-p)**2 for a,p in zip(actual,predicted))
    base = sum((a-b)**2 for a,b in zip(actual,baseline))
    return {"n":len(actual),"mae_log":sum(abs(a-p) for a,p in zip(actual,predicted))/len(actual),
            "rmse_log":math.sqrt(sse/len(actual)),"r2_oos":None if base==0 else 1-sse/base}
