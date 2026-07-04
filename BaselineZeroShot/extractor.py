# extractor.py

import pandas as pd
import os


def clean_text(text):
    if pd.isna(text):
        return ""
    return str(text).strip()


def extract_data(input_path, output_path):
    df = pd.read_csv(input_path)

    extracted = []

    for _, row in df.iterrows():
        post = clean_text(row.get("annotated_post_body"))

        # skip empty posts
        if not post or len(post) < 10:
            continue

        event_score = row.get("ES")
        effect_score = row.get("EFS")
        requirement_score = row.get("RS")

        event_q = clean_text(row.get("EMaskingQ"))
        effect_q = clean_text(row.get("EFSMaskingQ"))
        requirement_q = clean_text(row.get("RMaskingQ"))

        # skip if all questions missing
        if not (event_q or effect_q or requirement_q):
            continue

        extracted.append({
            "post": post,
            "event_score": event_score,
            "effect_score": effect_score,
            "requirement_score": requirement_score,
            "event_question": event_q,
            "effect_question": effect_q,
            "requirement_question": requirement_q
        })

    new_df = pd.DataFrame(extracted)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    new_df.to_csv(output_path, index=False)

    print(f"Saved {len(new_df)} samples to {output_path}")


if __name__ == "__main__":
    # extract_data("data/train.csv", "data/processed_train.csv")
    # extract_data("data/val.csv", "data/processed_val.csv")
    extract_data("data/test.csv", "data/processed_test.csv")