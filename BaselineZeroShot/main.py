# main.py

import pandas as pd
import re
from inference import run_inference
# from evaluation import evaluate # Uncomment if needed later
from config import DATA_PATH1, DATA_PATH2, OUTPUT_PATH

def get_datakaam_df():
    df = pd.read_csv(DATA_PATH1)

    def extract_spans(text):
        event = re.findall(r"<es>(.*?)<ee>", str(text))
        effect = re.findall(r"<efs>(.*?)<efe>", str(text))
        req = re.findall(r"<rs>(.*?)<re>", str(text))

        return {
            "event_span": " ".join(event),
            "effect_span": " ".join(effect),
            "req_span": " ".join(req)
        }

    spans = df["annotated_post_body"].apply(extract_spans)

    df = df[
        df["EMaskingQ"].notna() &
        df["EFSMaskingQ"].notna() &
        df["RMaskingQ"].notna()
    ]

    df["event_span"] = spans.apply(lambda x: x["event_span"])
    df["effect_span"] = spans.apply(lambda x: x["effect_span"])
    df["req_span"] = spans.apply(lambda x: x["req_span"])

    emotion_df = pd.read_csv(DATA_PATH2)

    df["final_emotion"] = emotion_df["final_emotion"]
    df["final_intensity"] = emotion_df["final_intensity"]
    df["gemma_cause"] = emotion_df["gemma_cause"]
    
    return df

def main():
    processed_df = get_datakaam_df()
    df = run_inference(processed_df, OUTPUT_PATH)

    df.to_json(OUTPUT_PATH, orient="records", indent=2)

if __name__ == "__main__":
    main()