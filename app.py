"""
AI Resume ↔ Job Description Matcher
-------------------------------------
Upload (or paste) a resume and a job description. An LLM scores the fit,
highlights missing keywords, and suggests concrete resume edits.

Run with:  streamlit run app.py
"""

import streamlit as st
from pypdf import PdfReader

from resume_matcher import SYSTEM_PROMPT, build_prompt, call_llm, parse_response

st.set_page_config(page_title="AI Resume Matcher", page_icon="🧩", layout="wide")

st.title("🧩 AI Resume ↔ Job Description Matcher")
st.caption("See how well your resume matches a job description — and exactly what to fix.")

# ---------------------------------------------------------------------------
# Sidebar: provider + API key
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("LLM Provider", ["OpenAI", "Anthropic"])
    api_key = st.text_input(f"{provider} API Key", type="password")
    default_model = "gpt-4o-mini" if provider == "OpenAI" else "claude-sonnet-4-6"
    model = st.text_input("Model", value=default_model)
    st.markdown("---")
    st.caption("Your API key stays in this browser session only — it is never saved to disk.")
    st.markdown("---")
    if st.button("Load sample resume + job description"):
        with open("sample_resume.txt") as f:
            st.session_state.resume_text_input = f.read()
        with open("sample_job_description.txt") as f:
            st.session_state.jd_text = f.read()

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Your Resume")
    resume_file = st.file_uploader("Upload a PDF", type=["pdf"])
    resume_text_input = st.text_area(
        "...or paste your resume text",
        height=260,
        key="resume_text_input",
    )

with col2:
    st.subheader("💼 Job Description")
    jd_text = st.text_area("Paste the job description", height=320, key="jd_text")

analyze = st.button("Analyze Match", type="primary")

# ---------------------------------------------------------------------------
# Run analysis
# ---------------------------------------------------------------------------
if analyze:
    resume_text = st.session_state.resume_text_input.strip()
    if resume_file is not None:
        reader = PdfReader(resume_file)
        resume_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    jd_text_value = st.session_state.jd_text.strip()

    if not api_key:
        st.error("Enter your API key in the sidebar first.")
    elif not resume_text:
        st.error("Upload a PDF or paste your resume text.")
    elif not jd_text_value:
        st.error("Paste a job description.")
    else:
        with st.spinner("Analyzing the match..."):
            try:
                prompt = build_prompt(resume_text, jd_text_value)
                raw = call_llm(provider, api_key, model, SYSTEM_PROMPT, prompt)
                st.session_state.result = parse_response(raw)
                st.session_state.result_error = None
            except Exception as e:
                st.session_state.result = None
                st.session_state.result_error = str(e)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if st.session_state.get("result_error"):
    st.error(f"Couldn't analyze that: {st.session_state.result_error}")

if st.session_state.get("result"):
    data = st.session_state.result
    score = int(data.get("match_score", 0))

    st.divider()
    st.subheader("Match Score")
    st.progress(min(max(score, 0), 100) / 100)
    st.metric("Overall Fit", f"{score}/100")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("✅ Strengths")
        strengths = data.get("strengths", [])
        if strengths:
            for s in strengths:
                st.markdown(f"- {s}")
        else:
            st.markdown("_None identified._")

    with c2:
        st.subheader("⚠️ Missing Keywords")
        missing = data.get("missing_keywords", [])
        if missing:
            st.markdown(" &nbsp; ".join(f"`{kw}`" for kw in missing))
        else:
            st.markdown("None found — good keyword coverage!")

    st.subheader("✍️ Suggested Edits")
    edits = data.get("suggested_edits", [])
    if edits:
        for e in edits:
            st.markdown(f"- {e}")
    else:
        st.markdown("_No specific edits suggested._")