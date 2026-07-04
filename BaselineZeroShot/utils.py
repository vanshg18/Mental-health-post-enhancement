import json
import re

def extract_json(text):
    if text is None:
        return None

    # 🔥 Try direct parse first
    try:
        return json.loads(text)
    except:
        pass

    # 🔥 Extract first valid JSON object using bracket matching
    start = text.find("{")
    if start == -1:
        return None

    stack = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            stack += 1
        elif text[i] == "}":
            stack -= 1

        if stack == 0:
            candidate = text[start:i+1]
            try:
                return json.loads(candidate)
            except:
                return None

    return None