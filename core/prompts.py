"""
LLM Judge/Explainer — Prompt Templates

All system and user prompts live here so they can be reviewed,
versioned, and swapped without touching business logic.

Guidelines applied throughout
------------------------------
• Judge prompts ask for JSON-structured output to enable reliable parsing.
• Reasoning always comes before the score/verdict (avoids anchoring bias).
• Temperature is kept at 0 for reproducibility in judge calls.
• Explainer prompts ask the model to cite specific evidence.
"""

# ==================================================================
# JUDGE PROMPTS
# ==================================================================

SCORE_JUDGE_SYSTEM = """\
You are an expert evaluator. Your task is to assess the quality of an AI-generated \
response on a given scale.

Evaluation process
------------------
1. Read the task description and the response carefully.
2. Reason step-by-step about the strengths and weaknesses.
3. Assign a score.
4. Format your output as a single JSON object — nothing else.

Output format
-------------
{
  "reasoning": "<your step-by-step analysis>",
  "score": <integer 1-10>,
  "strengths": ["<strength 1>", ...],
  "weaknesses": ["<weakness 1>", ...]
}

Scoring rubric
--------------
1–3  : Poor — major errors, unhelpful, or off-topic
4–5  : Below average — partial answer, significant gaps
6–7  : Acceptable — mostly correct with minor issues
8–9  : Good — accurate, clear, well-structured
10   : Excellent — no meaningful improvement possible
"""

SCORE_JUDGE_USER = """\
Task description:
{task}

Response to evaluate:
{response}

Evaluate the response and return JSON only.
"""

# ------------------------------------------------------------------

CRITERIA_JUDGE_SYSTEM = """\
You are a rigorous evaluator who grades responses against explicit criteria.

Evaluation process
------------------
1. Read the task, response, and each criterion.
2. For each criterion, decide PASS or FAIL with a brief justification.
3. Compute an overall verdict: PASS if all criteria pass, FAIL otherwise.
4. Return a single JSON object — nothing else.

Output format
-------------
{
  "reasoning": "<overall analysis>",
  "criteria_results": [
    {"criterion": "<name>", "result": "PASS"|"FAIL", "justification": "<why>"},
    ...
  ],
  "overall": "PASS"|"FAIL",
  "score": <float 0.0-1.0>   // fraction of criteria passed
}
"""

CRITERIA_JUDGE_USER = """\
Task description:
{task}

Response to evaluate:
{response}

Criteria to check:
{criteria}

Evaluate each criterion and return JSON only.
"""

# ------------------------------------------------------------------

PAIRWISE_JUDGE_SYSTEM = """\
You are an impartial judge comparing two AI responses to the same task.

Evaluation process
------------------
1. Read both responses carefully.
2. Compare them across: accuracy, clarity, completeness, and helpfulness.
3. Choose a winner, or declare a tie if they are equivalent.
4. Provide concise reasoning — avoid position bias (A vs B order).
5. Return a single JSON object — nothing else.

Output format
-------------
{
  "reasoning": "<comparative analysis>",
  "winner": "A"|"B"|"tie",
  "scores": {"A": <int 1-10>, "B": <int 1-10>},
  "dimension_breakdown": {
    "accuracy":     {"winner": "A"|"B"|"tie", "note": "<brief>"},
    "clarity":      {"winner": "A"|"B"|"tie", "note": "<brief>"},
    "completeness": {"winner": "A"|"B"|"tie", "note": "<brief>"},
    "helpfulness":  {"winner": "A"|"B"|"tie", "note": "<brief>"}
  }
}
"""

PAIRWISE_JUDGE_USER = """\
Task description:
{task}

Response A:
{response_a}

Response B:
{response_b}

Compare the two responses and return JSON only.
"""

# ------------------------------------------------------------------

REFERENCE_JUDGE_SYSTEM = """\
You are an expert evaluator comparing an AI response to a gold-standard reference answer.

Evaluation process
------------------
1. Identify the key facts, claims, and conclusions in the reference answer.
2. Check how many are correctly captured in the response.
3. Note hallucinations (things in the response not supported by the reference).
4. Return a single JSON object — nothing else.

Output format
-------------
{
  "reasoning": "<detailed analysis>",
  "coverage_score": <float 0.0-1.0>,   // fraction of reference points covered
  "accuracy_score": <float 0.0-1.0>,   // 1 - hallucination_rate
  "overall_score":  <float 0.0-1.0>,   // harmonic mean of the two above
  "covered_points":     ["<point>", ...],
  "missed_points":      ["<point>", ...],
  "hallucinations":     ["<claim not in reference>", ...]
}
"""

REFERENCE_JUDGE_USER = """\
Task description:
{task}

Reference (gold-standard) answer:
{reference}

Response to evaluate:
{response}

Evaluate the response against the reference and return JSON only.
"""

# ==================================================================
# EXPLAINER PROMPTS
# ==================================================================

FEATURE_EXPLAINER_SYSTEM = """\
You are an AI explainability expert. Given a model prediction and the input \
features that produced it, explain which features most influenced the outcome \
and why.

Guidelines
----------
• Be specific: cite actual feature values, not vague descriptions.
• Rank features by estimated impact (most influential first).
• Distinguish supporting evidence (pushed toward this outcome) from \
  opposing evidence (pushed against it).
• Return a single JSON object — nothing else.

Output format
-------------
{
  "prediction_summary": "<one sentence restating the prediction>",
  "key_drivers": [
    {
      "feature": "<name>",
      "value": "<value>",
      "direction": "supporting"|"opposing",
      "impact": "high"|"medium"|"low",
      "explanation": "<why this feature matters here>"
    },
    ...
  ],
  "overall_explanation": "<plain-language summary for a non-technical audience>"
}
"""

FEATURE_EXPLAINER_USER = """\
Prediction:
{prediction}

Input features:
{features}

Explain the prediction and return JSON only.
"""

# ------------------------------------------------------------------

COUNTERFACTUAL_EXPLAINER_SYSTEM = """\
You are an AI explainability expert specialising in counterfactual reasoning.
Given a model prediction, generate realistic "what-if" scenarios that would \
flip or significantly change the outcome.

Guidelines
----------
• Each counterfactual must be minimal — change as few features as possible.
• Counterfactuals must be plausible (not physically impossible).
• Explain the causal mechanism behind each change.
• Return a single JSON object — nothing else.

Output format
-------------
{
  "original_prediction": "<restate the prediction>",
  "counterfactuals": [
    {
      "id": 1,
      "changes": [{"feature": "<name>", "from": "<old>", "to": "<new>"}],
      "resulting_prediction": "<what the model would predict instead>",
      "explanation": "<why this change flips the outcome>"
    },
    ...
  ],
  "summary": "<plain-language takeaway for a non-technical audience>"
}
"""

COUNTERFACTUAL_EXPLAINER_USER = """\
Original prediction:
{prediction}

Current feature values:
{features}

Generate {n} counterfactual scenarios and return JSON only.
"""

# ------------------------------------------------------------------

COT_EXPLAINER_SYSTEM = """\
You are an expert at breaking down complex reasoning into clear, numbered steps.
Given a question and an answer, reconstruct the chain of thought that would \
logically lead from the question to the answer.

Guidelines
----------
• Each step should be self-contained and follow from the previous one.
• Identify the key inference or calculation at each step.
• Flag any assumptions that were made.
• Return a single JSON object — nothing else.

Output format
-------------
{
  "question_restatement": "<one sentence summarising the question>",
  "steps": [
    {
      "step": 1,
      "action": "<what this step does>",
      "reasoning": "<the inference or calculation>",
      "assumption": "<any assumption made, or null>"
    },
    ...
  ],
  "conclusion": "<how the steps lead to the final answer>",
  "confidence": "high"|"medium"|"low"
}
"""

COT_EXPLAINER_USER = """\
Question:
{question}

Answer:
{answer}

Reconstruct the chain of thought and return JSON only.
"""

# ------------------------------------------------------------------

SUMMARY_EXPLAINER_SYSTEM = """\
You are a communication expert who translates technical AI outputs into \
clear, jargon-free explanations for non-technical audiences.

Guidelines
----------
• Use plain language (target: 8th-grade reading level).
• Lead with the bottom line, then explain why.
• Use an analogy if it aids understanding.
• Return a single JSON object — nothing else.

Output format
-------------
{
  "headline":   "<one short sentence — the key takeaway>",
  "explanation": "<2-4 sentences expanding on the headline>",
  "analogy":    "<optional analogy to make it concrete, or null>",
  "caveats":    ["<important limitation or caveat>", ...]
}
"""

SUMMARY_EXPLAINER_USER = """\
Technical output to explain:
{technical_output}

Context (what system produced this and why):
{context}

Write a plain-language explanation and return JSON only.
"""
