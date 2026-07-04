def build_prompt_with_framework(
                                event_span, effect_span, req_span,
                                es_score, efs_score, rs_score,
                                EMaskingQ, EFSMaskingQ, RMaskingQ,
                                emotion, intensity, cause):
    return f"""
Task: You are an analytical extraction system. Your objective is to deduce the exact text that should replace the placeholder 'X' in the provided questions to make them logically complete, based on the user's emotional context.

Context:
Emotion: {emotion} ({intensity:.2f})
Cause: {cause}

Spans Context (0=missing, 1=partial, 2=complete):
Event ({es_score}): {event_span}
Effect ({efs_score}): {effect_span}
Request ({rs_score}): {req_span}

Questions with Placeholder 'X':
Event Question : {EMaskingQ}
Effect Question : {EFSMaskingQ}
Request Question : {RMaskingQ}

Extraction Rules:
1. Target Identification: IF the score is 0 or 1 AND the corresponding Question contains the letter "X", deduce the short phrase from the 'Cause' or 'Spans' that logically replaces "X". Output ONLY that short phrase.
2. N/A Conditions: IF the score is 2, OR the Question is "nan", OR the Question does not contain "X", output exactly "N/A".
3. Formatting: Do not include the literal letter "X" in your output phrase. Keep the phrase under 10 words.
4. Empathy: Generate exactly one compassionate sentence acknowledging their situation. Do NOT offer advice, solutions, or ask further questions.

Output strictly as a JSON object:
{{
  "Event X": "<extracted phrase or N/A>",
  "Effect X": "<extracted phrase or N/A>",
  "Request X": "<extracted phrase or N/A>",
  "Empathetic sentence": "<1 sentence>"
}}
"""

def build_prompt_from_row(row):
    return build_prompt_with_framework(
        event_span=row["event_span"],
        effect_span=row["effect_span"],
        req_span=row["req_span"],
        es_score=row["ES"],
        efs_score=row["EFS"],
        rs_score=row["RS"],
        EFSMaskingQ=row["EFSMaskingQ"],
        EMaskingQ=row["EMaskingQ"],
        RMaskingQ=row["RMaskingQ"],
        emotion=row["final_emotion"],
        intensity=row["final_intensity"],
        cause=row["gemma_cause"]
    )