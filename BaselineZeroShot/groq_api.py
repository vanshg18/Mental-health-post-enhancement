import requests
import time
from config import API_KEYS, MODEL_NAME, TEMPERATURE, MAX_TOKENS

URL = "https://api.groq.com/openai/v1/chat/completions"


def call_groq(prompt: str, idx=0, retries=3):
    for attempt in range(retries):
        api_key = API_KEYS[idx % len(API_KEYS)]   # rotate keys

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS
        }

        response = requests.post(URL, headers=headers, json=payload)

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        error_text = response.text
        print("Error:", error_text)

        # 🔥 handle rate limit
        if "rate_limit" in error_text:
            print("⏳ Sleeping for 5 seconds...")
            time.sleep(5)
        else:
            break

    return None