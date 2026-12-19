import os
import re
import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]


def guard(text):
    if text is None or not str(text).strip():
        return "empty"
    s = str(text)
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(b in low for b in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        self.allowed_times = [t for t in self.allowed_times if t > timestamp - self.window_seconds]
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    rows = []
    for r in tests.itertuples(index=False):
        got = guard(r.text)
        rows.append((r.test_id, r.expected, got, got == r.expected))
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv(
        "outputs/guard_results.csv", index=False
    )

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    ts_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [(i, ts, limiter.allow(ts)) for i, ts in enumerate(ts_list)]
    pd.DataFrame(rl_rows, columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False
    )
    print("E3 guards complete.")


if __name__ == "__main__":
    main()