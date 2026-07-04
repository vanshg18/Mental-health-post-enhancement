from evaluate import load
import numpy as np

bleu = load("bleu")
rouge = load("rouge")
meteor = load("meteor")
bertscore = load("bertscore")

def normalize(text):
    return str(text).lower().strip()

def evaluate(df):
    preds, refs = [], []

    for _, row in df.iterrows():
        pred = " ".join([
            str(row["event_question_pred"]),
            str(row["effect_question_pred"]),
            str(row["requirement_question_pred"])
        ])
        ref = " ".join([
            str(row["event_question_gt"]),
            str(row["effect_question_gt"]),
            str(row["requirement_question_gt"])
        ])

        preds.append(normalize(pred))
        refs.append(normalize(ref))

    # =========================
    # BLEU (B1, B2, B3, B4)
    # =========================
    bleu1 = bleu.compute(predictions=preds, references=[[r] for r in refs], max_order=1)
    bleu2 = bleu.compute(predictions=preds, references=[[r] for r in refs], max_order=2)
    bleu3 = bleu.compute(predictions=preds, references=[[r] for r in refs], max_order=3)
    bleu4 = bleu.compute(predictions=preds, references=[[r] for r in refs], max_order=4)

    # =========================
    # ROUGE (F1 scores)
    # =========================
    rouge_scores = rouge.compute(predictions=preds, references=refs)

    # =========================
    # METEOR
    # =========================
    meteor_score = meteor.compute(predictions=preds, references=refs)

    # =========================
    # BERTScore (avg)
    # =========================
    bs = bertscore.compute(predictions=preds, references=refs, lang="en")

    bert_p = np.mean(bs["precision"])
    bert_r = np.mean(bs["recall"])
    bert_f1 = np.mean(bs["f1"])

    # =========================
    # FINAL FORMAT (paper style)
    # =========================
    results = {
        "R1": rouge_scores["rouge1"],
        "R2": rouge_scores["rouge2"],
        "RL": rouge_scores["rougeL"],

        "B1": bleu1["bleu"],
        "B2": bleu2["bleu"],
        "B3": bleu3["bleu"],
        "B4": bleu4["bleu"],

        "BERTScore": {
            "P": bert_p,
            "R": bert_r,
            "F1": bert_f1
        },

        "METEOR": meteor_score["meteor"]
    }

    return results