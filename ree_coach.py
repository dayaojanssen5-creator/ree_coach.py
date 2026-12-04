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


# --- Structured Output Schema ---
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
        description="One formula or substitution per item, with clear spacing and explicit * multiplication signs"
    )
    calculator_tip: str = Field(
        description="Calculator keystroke/memory/mode tip and rounding warning"
    )
    trap_watch: str = Field(description="Common REE exam traps to avoid")
    answer_summary: str = Field(
        description="Clean, easy-to-read step-by-step summary and final answer with units"
    )


# --- API Key Helper (Works with Streamlit Cloud Secrets & Local Env) ---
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


# --- Memory & Pattern Learning Engine ---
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


# --- AI Solver & Learner (Text or Image) ---
def solve_and_learn_with_ai(
    question_text: str | None = None, pil_image: Image.Image | None = None
) -> EECoachResponse:
    client = get_gemini_client()
    prompt = (
        "You are a Philippine REE Board Exam Coach specializing in Mathematics, ESAS, "
        "and Electrical Engineering Professional Subjects. Analyze the given problem. "
        "Formatting rules for readability:\n"
        "- Keep 'approach_steps' short, clear actions (1 step per item).\n"
        "- Put EVERY single formula or substitution on its OWN separate item in 'formulas' "
        "(one formula per line, never mash multiple equations together on one line).\n"
        "- Always write explicit operators and spaces around symbols (for example: "
        "R = l / (mu_0 * mu_r * A), using * for multiplication and ^ for exponents).\n"
        "- Keep 'answer_summary' clean, well-spaced, and easy to read with units clearly shown."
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
