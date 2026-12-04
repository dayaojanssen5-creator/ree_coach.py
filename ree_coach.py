import cmath
import difflib
import io
import json
import math
import os
import re
from google import genai
from PIL import Image
from pydantic import BaseModel, Field
import streamlit as st

MEMORY_FILE = "ee_memory.json"


class EECoachResponse(BaseModel):
    extracted_question: str = Field(
        description="Cleanly transcribed problem statement"
    )
    subject: str = Field(
        description="One of: Mathematics, ESAS, or EE Professional Subjects"
    )
    topic: str = Field(description="Specific sub-topic")
    approach_steps: list[str] = Field(
        description="2-4 short, clear steps on how to approach the problem"
    )
    formulas: list[str] = Field(
        description=(
            "List of clean LaTeX math expressions (one per item, NO surrounding $ or $$ delimiters), "
            "using LaTeX like \\frac{...}{...}, \\sqrt{...}, subscripts like P_T or \\mu_0, and \\times for multiplication"
        )
    )
    calculator_tip: str = Field(
        description=(
            "Short calculator keystroke/memory/mode tip using $...$ for math expressions "
            "(for example: $4\\pi \\times 10^{-7}$), plus rounding warning"
        )
    )
    trap_watch: str = Field(
        description=(
            "Common REE exam traps to avoid, using $...$ for any math expressions or powers"
        )
    )
    answer_summary: str = Field(
        description=(
            "Clean step-by-step worked summary in Markdown. Use $...$ for inline math and $$...$$ on its own lines "
            "for key equations and final numerical answers with units."
        )
    )


def get_gemini_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            if "GEMINI_API_KEY" in st.secrets:
                api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add GEMINI_API_KEY in Streamlit Cloud Secrets (or environment variables)."
        )
    return genai.Client(api_key=api_key)


def normalize_question(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<num>", text)
    text = re.sub(r"[^\w\s<>]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_memory(filepath: str = MEMORY_FILE) -> list[dict]:
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []


def save_memory(records: list[dict], filepath: str = MEMORY_FILE) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def find_similar_question(
    question: str, records: list[dict], threshold: float = 0.65
) -> tuple[dict | None, float]:
    target_norm = normalize_question(question)
    target_tokens = set(target_norm.split())
    best_record = None
    best_score = 0.0

    for rec in records:
        rec_norm = rec.get("normalized_question") or normalize_question(
            rec.get("question", "")
        )
        seq_ratio = difflib.SequenceMatcher(None, target_norm, rec_norm).ratio()
        rec_tokens = set(rec_norm.split())
        union = target_tokens | rec_tokens
        jaccard = (len(target_tokens & rec_tokens) / len(union)) if union else 0.0
        score = 0.65 * seq_ratio + 0.35 * jaccard
        if score > best_score:
            best_score = score
            best_record = rec

    if best_record and best_score >= threshold:
        return best_record, best_score
    return None, best_score


def learn_problem(
    question: str,
    subject: str,
    topic: str,
    approach_steps: list[str],
    formulas: list[str],
    calculator_tip: str,
    trap_watch: str,
    answer_summary: str,
    filepath: str = MEMORY_FILE,
) -> dict:
    records = load_memory(filepath)
    entry = {
        "question": question.strip(),
        "normalized_question": normalize_question(question),
        "subject": subject.strip(),
        "topic": topic.strip(),
        "approach_steps": [s.strip() for s in approach_steps if s.strip()],
        "formulas": [fm.strip() for fm in formulas if fm.strip()],
        "calculator_tip": calculator_tip.strip(),
        "trap_watch": trap_watch.strip(),
        "answer_summary": answer_summary.strip(),
    }
    records.append(entry)
    save_memory(records, filepath)
    return entry


def strip_dollar_wrappers(expr: str) -> str:
    expr = expr.strip()
    if expr.startswith("$$") and expr.endswith("$$") and len(expr) > 4:
        return expr[2:-2].strip()
    if expr.startswith("$") and expr.endswith("$") and len(expr) > 2:
        return expr[1:-1].strip()
    return expr


def clean_math_text(text: str) -> str:
    if not text:
        return text
    # Convert unformatted pi / 10^-n patterns outside $...$ into clean inline LaTeX
    text = re.sub(r"(\d)\s*pi\b", r"$\1 \\times \\pi$", text, flags=re.IGNORECASE)
    text = re.sub(r"\bpi\s*(\d)", r"$\\pi \\times \1$", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d)\s*\*\s*10\^\{?(-?\d+)\}?", r"$\1 \\times 10^{\2}$", text)
    text = re.sub(r"(\d)(10\^\{?-?\d+\}?)", r"$\1 \\times 10^{\2}$", text)
    text = re.sub(r"10\^\{?(-?\d+)\}?", r"$10^{\1}$", text)
    # Collapse accidental adjacent $$ ... $$
    text = text.replace("$$", "$")
    return text.strip()


def solve_and_learn_with_ai(
    question_text: str | None = None, pil_image: Image.Image | None = None
) -> EECoachResponse:
    client = get_gemini_client()
    prompt = (
        "You are a Philippine REE Board Exam Coach specializing in Mathematics, ESAS, "
        "and Electrical Engineering Professional Subjects. Analyze the given problem clearly.\n"
        "Formatting rules:\n"
        "- Keep 'approach_steps' short and clear (1 step per item).\n"
        "- In 'formulas', put ONE formula or substitution per item using valid LaTeX syntax "
        "(do NOT include $ or $$ signs inside 'formulas'). Example: "
        "\\mathcal{R} = \\frac{l}{\\mu_0 \\mu_r A} or k = \\frac{M}{\\sqrt{L_1 L_2}}.\n"
        "- In 'calculator_tip' and 'trap_watch', keep them short and clear, and wrap any "
        "math expressions or powers in $...$ (for example: $4\\pi \\times 10^{-7}$ instead of 4pi10^-7).\n"
        "- In 'answer_summary', write a clear step-by-step solution using LaTeX ($...$ inline and "
        "$$...$$ for display lines) with proper units and final values."
    )

    contents = []
    if pil_image is not None:
        contents.append(pil_image)
    if question_text:
        contents.append(f"{prompt}\n\nProblem:\n{question_text}")
    else:
        contents.append(prompt)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config={
            "response_mime_type": "application/json",
            "response_schema": EECoachResponse,
        },
    )
    return EECoachResponse.model_validate_json(response.text)


def seed_default_memory() -> None:
    if load_memory():
        return

    learn_problem(
        question=(
            "What is the coefficient of coupling of two coils whose mutual inductance is 1 H "
            "and whose self-inductance are 1.2 and 2 H?"
        ),
        subject="EE Professional Subjects",
        topic="Magnetically Coupled Coils",
        approach_steps=[
            "Identify mutual inductance $M$ and self-inductances $L_1$ and $L_2$ in henrys ($\\text{H}$).",
            "Multiply $L_1$ and $L_2$ first, then take the square root for the denominator.",
            "Divide $M$ by $\\sqrt{L_1 L_2}$ and check that $0 \\le k \\le 1$.",
        ],
        formulas=[
            "k = \\frac{M}{\\sqrt{L_1 L_2}}",
            "k = \\frac{1}{\\sqrt{1.2 \\times 2}}",
        ],
        calculator_tip="Enter $1 / \\sqrt{1.2 \\times 2}$ in one chain without rounding intermediate square roots.",
        trap_watch="Do not invert the fraction to $\\sqrt{L_1 L_2} / M$ (gives $k > 1$ for passive coils).",
        answer_summary="$$k = \\frac{1}{\\sqrt{1.2 \\times 2}} = \\frac{1}{\\sqrt{2.4}} \\approx 0.6455$$",
    )


def render_guidance(
    subject: str,
    topic: str,
    approach_steps: list[str],
    formulas: list[str],
    calculator_tip: str,
    trap_watch: str,
    answer_summary: str,
    reveal_answer: bool,
) -> None:
    st.markdown(f"**Subject & Topic:** `{subject}` — *{topic}*")

    st.markdown("### 1. How to Approach This Problem")
    for i, step in enumerate(approach_steps, start=1):
        st.markdown(f"**Step {i}:** {step}")

    st.markdown("### 2. Formula(s) Needed")
    for fm in formulas:
        cleaned = strip_dollar_wrappers(fm)
        if cleaned:
            try:
                st.latex(cleaned)
            except Exception:
                st.code(cleaned, language="text")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 3. Calculator Technique")
        st.info(clean_math_text(calculator_tip) or "N/A")
    with col2:
        st.markdown("### 4. Board Exam Trap Watch")
        st.warning(clean_math_text(trap_watch) or "N/A")

    if reveal_answer:
        st.markdown("### 5. Step-by-Step Solution / Answer")
        st.markdown(answer_summary or "N/A")
    else:
        st.caption("Toggle **Show Answer** on whenever you want to check the full worked solution.")


st.set_page_config(page_title="REE Board Exam Coach", page_icon="⚡", layout="wide")
seed_default_memory()

st.title("⚡ REE Board Exam Coach")
st.caption("Mathematics • ESAS • EE Professional Subjects — Auto-Solves, Gives Formulas & Learns Every Question")

mode = st.sidebar.radio(
    "Navigation",
    ["Ask / Type Question", "Camera Scan / Photo", "Learned Memory Bank"],
)

st.sidebar.divider()
mem_records = load_memory(MEMORY_FILE)
st.sidebar.write(f"Learned patterns: **{len(mem_records)}**")
st.sidebar.download_button(
    label="Download Memory Backup (.json)",
    data=json.dumps(mem_records, indent=2, ensure_ascii=False),
    file_name="ee_memory.json",
    mime="application/json",
)

confirm_clear = st.sidebar.checkbox("Confirm clearing learned memory")
if st.sidebar.button("Clear Old Memory", disabled=not confirm_clear):
    save_memory([], MEMORY_FILE)
    seed_default_memory()
    st.sidebar.success("Old memory cleared and reset to starter example.")
    st.rerun()

if mode == "Ask / Type Question":
    st.subheader("Type or Paste Any Question")
    question = st.text_area(
        "Enter a Math, ESAS, or EE problem:",
        height=120,
        placeholder="Paste any board exam question here...",
    )
    reveal_answer = st.toggle("Show Answer", value=False)

    if st.button("Get Approach & Formulas", type="primary"):
        if not question.strip():
            st.warning("Please enter a problem first.")
        else:
            records = load_memory(MEMORY_FILE)
            match, score = find_similar_question(question, records)

            if match:
                st.success(f"Instant Recall from Memory ({score:.0%} match)!")
                st.caption(f"Matched learned pattern: {match['question']}")
                render_guidance(
                    subject=match.get("subject", "EE Professional Subjects"),
                    topic=match.get("topic", "General"),
                    approach_steps=match.get("approach_steps", []),
                    formulas=match.get("formulas", []),
                    calculator_tip=match.get("calculator_tip", ""),
                    trap_watch=match.get("trap_watch", ""),
                    answer_summary=match.get("answer_summary", ""),
                    reveal_answer=reveal_answer,
                )
            else:
                try:
                    with st.spinner("New question! Analyzing formulas, approach, and saving to memory..."):
                        result = solve_and_learn_with_ai(question_text=question)
                        learn_problem(
                            question=question,
                            subject=result.subject,
                            topic=result.topic,
                            approach_steps=result.approach_steps,
                            formulas=result.formulas,
                            calculator_tip=result.calculator_tip,
                            trap_watch=result.trap_watch,
                            answer_summary=result.answer_summary,
                            filepath=MEMORY_FILE,
                        )
                    st.success("Solved & Learned! Saved to memory for future similar questions.")
                    render_guidance(
                        subject=result.subject,
                        topic=result.topic,
                        approach_steps=result.approach_steps,
                        formulas=result.formulas,
                        calculator_tip=result.calculator_tip,
                        trap_watch=result.trap_watch,
                        answer_summary=result.answer_summary,
                        reveal_answer=reveal_answer,
                    )
                except Exception as exc:
                    st.error(str(exc))

elif mode == "Camera Scan / Photo":
    st.subheader("Scan a Problem with Your Phone Camera")
    reveal_answer = st.toggle("Show Answer", value=False)

    cam_photo = st.camera_input("Take a photo of the question")
    uploaded_photo = st.file_uploader(
        "Or upload a photo / screenshot", type=["png", "jpg", "jpeg", "webp"]
    )

    active_bytes = cam_photo.getvalue() if cam_photo else (uploaded_photo.getvalue() if uploaded_photo else None)

    if active_bytes is not None:
        pil_img = Image.open(io.BytesIO(active_bytes))
        if st.button("Scan, Solve & Learn", type="primary"):
            try:
                with st.spinner("Reading image and learning problem..."):
                    result = solve_and_learn_with_ai(pil_image=pil_img)
                    learn_problem(
                        question=result.extracted_question,
                        subject=result.subject,
                        topic=result.topic,
                        approach_steps=result.approach_steps,
                        formulas=result.formulas,
                        calculator_tip=result.calculator_tip,
                        trap_watch=result.trap_watch,
                        answer_summary=result.answer_summary,
                        filepath=MEMORY_FILE,
                    )
                st.markdown("### Transcribed Problem")
                st.write(result.extracted_question)
                st.success("Learned and saved to memory!")
                render_guidance(
                    subject=result.subject,
                    topic=result.topic,
                    approach_steps=result.approach_steps,
                    formulas=result.formulas,
                    calculator_tip=result.calculator_tip,
                    trap_watch=result.trap_watch,
                    answer_summary=result.answer_summary,
                    reveal_answer=reveal_answer,
                )
            except Exception as exc:
                st.error(str(exc))

elif mode == "Learned Memory Bank":
    st.subheader("All Learned Questions & Formulas")
    records = load_memory(MEMORY_FILE)
    for idx, rec in enumerate(records, start=1):
        with st.expander(f"{idx}. [{rec.get('subject')}] {rec.get('topic')} — {rec.get('question')}"):
            for s_i, s in enumerate(rec.get("approach_steps", []), start=1):
                st.markdown(f"- **Step {s_i}:** {s}")
            st.markdown("**Formulas:**")
            for fm in rec.get("formulas", []):
                cleaned = strip_dollar_wrappers(fm)
                try:
                    st.latex(cleaned)
                except Exception:
                    st.code(cleaned, language="text")
            st.markdown("**Calculator Tip:**")
            st.markdown(clean_math_text(rec.get("calculator_tip", "")))
            st.markdown("**Trap Watch:**")
            st.markdown(clean_math_text(rec.get("trap_watch", "")))
            st.markdown("**Answer:**")
            st.markdown(rec.get("answer_summary", ""))
