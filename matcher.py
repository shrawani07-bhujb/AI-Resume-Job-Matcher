"""
resume_matcher.py
------------------
Handles: (1) building the prompt from resume + job description text,
(2) calling an LLM (OpenAI or Anthropic) to evaluate the match,
(3) parsing the model's JSON response into a Python dict.
"""

import json
import re

SYSTEM_PROMPT = """You are an expert resume reviewer and technical recruiter.
Given a candidate's resume text and a job description, evaluate how well the
resume matches the job.

Respond with ONLY a JSON object (no markdown fences, no extra text) with these keys:
- "match_score": integer from 0 to 100
- "strengths": list of short strings — skills/experience that align well with the role
- "missing_keywords": list of short strings — important skills/keywords from the job
  description that are missing or under-represented in the resume
- "suggested_edits": list of short, actionable strings suggesting specific resume
  improvements (e.g. rewording a bullet, adding a skill, quantifying an achievement)

Be specific and honest. Do not invent resume content that isn't there, and do not
invent job requirements that aren't in the description.
"""


def build_prompt(resume_text: str, job_description: str) -> str:
    return (
        f"RESUME:\n{resume_text.strip()}\n\n"
        f"JOB DESCRIPTION:\n{job_description.strip()}\n\n"
        "Evaluate the match and respond with the JSON object described in the system prompt."
    )


def call_llm(provider: str, api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    if provider == "OpenAI":
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return resp.choices[0].message.content
    else:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")


def parse_response(raw: str) -> dict:
    """Parse the model's reply as JSON, stripping markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```$", "", text).strip()
    return json.loads(text)