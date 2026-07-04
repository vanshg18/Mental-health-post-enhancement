# inference.py

import pandas as pd
import os
import json
from prompt import build_prompt_from_row
from groq_api import call_groq
from utils import extract_json
import time

def clean(x):
    if x is None:
        return ""
    return str(x).strip()

def run_inference(df, output_path, debug=False):

    if debug:
        df = df.sample(20, random_state=42)

    # 🔥 load existing progress if exists
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            results = json.load(f)
        print(f"🔁 Resuming from {len(results)} samples")
    else:
        results = []

    processed_indices = set([r["idx"] for r in results])

    success = 0
    fail = 0

    total = len(df)

    for idx, row in df.iterrows():

        # ⏩ skip already processed
        if idx in processed_indices:
            continue

        print(f"\n🔄 Processing {idx+1}/{total}")

        post = row.get("post", "")

        prompt = build_prompt_from_row(row)
        response = call_groq(prompt, idx)

        if response is None:
            print(f"❌ API failed at {idx}")
            fail += 1
            continue

        parsed = extract_json(response)

        if parsed is None:
            print(f"❌ JSON failed at {idx}")
            fail += 1
            continue

        # Keep everything from the row so we don't lose any columns from dataKaam.ipynb context
        result = row.to_dict()
        
        # Add index as required by logic, and the newly parsed JSON fields
        result.update({
            "idx": idx,
            "Event_X_pred": clean(parsed.get("Event X")),
            "Effect_X_pred": clean(parsed.get("Effect X")),
            "Request_X_pred": clean(parsed.get("Request X")),
            "Empathetic_sentence_pred": clean(parsed.get("Empathetic sentence")),
        })

        results.append(result)
        success += 1

        # 💾 SAVE AFTER EACH SAMPLE
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        time.sleep(1)

    print("\n====== FINAL STATS ======")
    print(f"Total: {total}")
    print(f"Processed: {len(results)}")
    print(f"New Success: {success}")
    print(f"Fails: {fail}")

    return pd.DataFrame(results)