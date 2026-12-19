import json

CONTRACT = {
    "reasoning": {"type": "string", "description": "one sentence"},
    "customer_name": {"type": "string_or_null"},
    "product": {"type": "string_or_null"},
    "issue_type": {"type": "enum", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "enum", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number_or_null"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    schema_str = json.dumps(CONTRACT)
    parts = [
        "Write only valid JSON following this contract:",
        schema_str,
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Response must be a JSON object")
    return obj


def check(result):
    problems = []
    for key in CONTRACT:
        if key not in result:
            problems.append(f"missing key {key}")
    for key, val in result.items():
        if key not in CONTRACT:
            continue
        rule = CONTRACT[key]
        t = rule["type"]
        if t == "string":
            if not isinstance(val, str):
                problems.append(f"{key} must be string")
        elif t == "string_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"{key} must be string or null")
        elif t == "enum":
            if val not in rule["allowed"]:
                problems.append(f"{key} must be one of {rule['allowed']}")
        elif t == "boolean":
            if not isinstance(val, bool):
                problems.append(f"{key} must be boolean")
        elif t == "number_or_null":
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                problems.append(f"{key} must be number or null")
    return problems