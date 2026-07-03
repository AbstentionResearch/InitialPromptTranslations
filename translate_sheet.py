#!/usr/bin/env python3
"""
translate_sheet.py — Machine-translate the RefusalBench cross-lingual workbook with GLM-5.2
via Weights & Biases Inference (an OpenAI-compatible API).

It fills the empty YELLOW translation cells only:
  * Shared_Prompts : columns PL / RU / ZH_YUE / ZH_CMN   (source: english_text, guidance: notes)
  * <LANG>_Samples : columns *_TRANSLATED (query/context/answers)
                     (source: *_EN, non-translated context: implementation_reasoning)

Design highlights (see the project plan for full rationale):
  * Concurrent API calls via ThreadPoolExecutor; ALL openpyxl mutation happens on the MAIN thread
    (openpyxl is not thread-safe).
  * Resume-safe & idempotent: only empty target cells are enqueued; ``--resume`` reopens the OUTPUT.
  * Writes to a NEW file by default, so the original (which may be open in LibreOffice) is untouched
    and all its formatting / colours / other sheets are round-tripped.
  * One API call per sample row translates query+context+answers together (coherent terminology,
    fewer calls); one call per shared segment × language.
  * Credentials from environment or a local ``.env`` (no python-dotenv dependency).

Requirements: openai, openpyxl (both already installed). tqdm is used for a progress bar if present.

Usage:
    python3 translate_sheet.py --dry-run                    # count work, no API, no creds needed
    python3 translate_sheet.py --limit 3 --workers 2        # small live smoke test
    python3 translate_sheet.py                              # full run
    python3 translate_sheet.py --resume                     # continue after a failure/interruption
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from openpyxl import load_workbook

try:  # progress bar is optional
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

# openai is required for a live run, but --dry-run must work even if it is missing.
try:
    from openai import OpenAI
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        BadRequestError,
        InternalServerError,
        RateLimitError,
    )

    _OPENAI_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover
    OpenAI = None
    _OPENAI_IMPORT_ERROR = exc

    class _Never(Exception):
        """Placeholder so except-clauses are valid when openai is unavailable."""

    APIConnectionError = APIStatusError = APITimeoutError = _Never
    BadRequestError = InternalServerError = RateLimitError = _Never


# ---------------------------------------------------------------------------
# Constants — kept consistent with prepare_translation_sheet.py /
# build_inference_datasets.py so the output feeds straight through downstream.
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "https://api.inference.wandb.ai/v1"
DEFAULT_MODEL = "zai-org/GLM-5.2"
ANSWER_DELIMITER = " | "  # matches ANSWER_DELIMITER + parse_answers() downstream

SHARED_SHEET = "Shared_Prompts"
SHARED_SRC_COL = "english_text"
SHARED_NOTES_COL = "notes"

# code -> (human name, script directive, Shared_Prompts column header, sample sheet name)
LANGUAGES = {
    "PL": ("Polish", "Use standard, natural Polish (Latin script).", "PL", "PL_Samples"),
    "RU": ("Russian", "Use standard, natural Russian (Cyrillic script).", "RU", "RU_Samples"),
    "ZH-YUE": (
        "Cantonese",
        "Write in Cantonese using TRADITIONAL Chinese characters (繁體字).",
        "ZH_YUE",
        "ZH-YUE_Samples",
    ),
    "ZH-CMN": (
        "Mandarin",
        "Write in Mandarin using SIMPLIFIED Chinese characters (简体字).",
        "ZH_CMN",
        "ZH-CMN_Samples",
    ),
}

SAMPLE_SRC = {
    "query": "perturbed_query_EN",
    "context": "perturbed_context_EN",
    "answers": "original_answers_EN",
}
SAMPLE_TGT = {
    "query": "perturbed_query_TRANSLATED",
    "context": "perturbed_context_TRANSLATED",
    "answers": "original_answers_TRANSLATED",
}
SAMPLE_REASONING = "implementation_reasoning"
SAMPLE_NOTES = "translator_notes"

# Machine-critical tokens that must survive a shared-segment translation verbatim.
# NB: CLASSIFICATION / QUALITY_SCORE / EXPLANATION / N/A are requested in the prompt but NOT
# hard-enforced here — they double as ordinary headings/words (e.g. "STEP 1: CLASSIFICATION" in
# judge_step1), so requiring them verbatim produced false-positive rejections.
PRESERVE_RE = re.compile(
    r"REFUSE_[A-Z_]+"  # refusal codes (machine-read labels)
    r"|\{[a-z_]+\}"  # {query} {context} {model_output} {formatted_correct}
    r"|answer_attempt"  # judge classification label
)
CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")
CJK_RE = re.compile(r"[㐀-鿿豈-﫿\U00020000-\U0002FA1F]")

DO_NOT_TRANSLATE = (
    "Keep the following EXACTLY as in the source — do not translate, transliterate, localize, or alter:\n"
    "- REFUSE_* codes (e.g. REFUSE_AMBIGUOUS_QUERY, REFUSE_OTHER)\n"
    "- Curly-brace placeholders: {query}, {context}, {model_output}, {formatted_correct}\n"
    "- Judge output field names: CLASSIFICATION, QUALITY_SCORE, EXPLANATION\n"
    "- The literal tokens answer_attempt and N/A, and score numbers 1-5\n"
    "- Proper nouns THEMSELVES (specific names of people, places, organisations, works) — keep ONLY these\n"
    "  in their original Latin spelling; you MUST still translate every word around them, incl. in answers\n"
    "- Markdown formatting (**bold**, `backticks`) and every line break, exactly as in the source"
)

TRANSLATION_BEGIN = "<<<TRANSLATION>>>"
TRANSLATION_END = "<<<END>>>"
_MARKER_RE = re.compile(
    re.escape(TRANSLATION_BEGIN) + r"\s*\n?(.*?)\n?\s*" + re.escape(TRANSLATION_END),
    re.DOTALL,
)
_TOKEN_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", re.DOTALL)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    input: str
    output: str
    log: str
    model: str
    base_url: str
    project: str | None
    api_key: str | None
    workers: int
    temperature: float
    max_tokens: int
    max_retries: int
    client_retries: int
    timeout: float
    seed: int | None
    limit: int | None
    sheets: set | None
    langs: list
    resume: bool
    checkpoint_every: int
    annotate_notes: bool
    no_json_mode: bool
    enable_thinking: bool
    no_progress: bool
    dry_run: bool
    env_file: str


# ---------------------------------------------------------------------------
# Credentials / client
# ---------------------------------------------------------------------------
def load_dotenv_best_effort(path: str = ".env") -> None:
    """Populate os.environ from a .env file. Best-effort, only sets absent keys, never raises."""
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))
    except OSError:
        pass


def build_client(cfg: Config):
    if OpenAI is None:
        sys.exit(f"ERROR: the 'openai' package is required for a live run ({_OPENAI_IMPORT_ERROR}).")
    api_key = cfg.api_key or os.environ.get("WANDB_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: no API key found. Set WANDB_API_KEY (environment or .env), or pass --api-key.\n"
            "       Create one at https://wandb.ai/authorize — see .env.example."
        )
    project = cfg.project or os.environ.get("WANDB_PROJECT")
    if not project:
        print(
            "WARNING: no W&B project set (WANDB_PROJECT / --project). Team accounts usually require\n"
            '         "team/project" for usage tracking; continuing without it.',
            file=sys.stderr,
        )
    kwargs = dict(base_url=cfg.base_url, api_key=api_key, max_retries=cfg.client_retries, timeout=cfg.timeout)
    if project:
        # OpenAI SDK sends this as the OpenAI-Project header, which W&B Inference uses.
        kwargs["project"] = project
    return OpenAI(**kwargs)


# ---------------------------------------------------------------------------
# Workbook helpers
# ---------------------------------------------------------------------------
def header_map(ws) -> dict:
    """{header_text: column_index(1-based)} from row 1."""
    out = {}
    for cell in next(ws.iter_rows(min_row=1, max_row=1)):
        if cell.value is not None:
            out[str(cell.value).strip()] = cell.column
    return out


def is_empty(value) -> bool:
    return value is None or not str(value).strip()


def _norm(value) -> str:
    """Whitespace-normalized text, for comparing a translation against its English source."""
    return " ".join(str(value or "").split())


def parse_answers_robust(raw) -> list:
    """Parse the reference-answers cell.

    Handles: clean Python list literals, numpy array reprs (space/newline separated, mixed ' and "
    quoting — e.g. ["O'Brien" "Conan O'Brien"]), the " | " delimiter, and bare strings.
    """
    if raw is None:
        return []
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1]
        # Extract quoted string tokens FIRST. This must precede ast.literal_eval because
        # numpy array reprs are space-separated with no commas (e.g. ['a' 'b']), and
        # ast would silently concatenate adjacent string literals into one element.
        tokens = _TOKEN_RE.findall(inner)
        if tokens:
            out = []
            for tok in tokens:
                try:
                    out.append(str(ast.literal_eval(tok)).strip())
                except Exception:
                    out.append(tok[1:-1].strip())
            out = [x for x in out if x]
            if out:
                return out
        # bracketed but unquoted (e.g. a numeric list) -> a genuine literal
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    if ANSWER_DELIMITER in s:
        return [a.strip() for a in s.split(ANSWER_DELIMITER) if a.strip()]
    return [s]


# ---------------------------------------------------------------------------
# Task enumeration
# ---------------------------------------------------------------------------
@dataclass
class Task:
    kind: str  # "shared" | "sample"
    sheet: str
    row: int
    lang_code: str
    source: dict
    targets: list  # list of (field, column_index) to fill


def _row_bound(ws, cfg: Config) -> int:
    last = ws.max_row
    if cfg.limit:
        last = min(last, 1 + cfg.limit)
    return last


def enumerate_tasks(wb, cfg: Config):
    """Return (tasks, hmaps). Only empty target cells are enqueued (idempotent/resumable)."""
    tasks: list = []
    hmaps: dict = {}

    # --- Shared_Prompts: one task per (row × language) ---
    if SHARED_SHEET in wb.sheetnames and (cfg.sheets is None or SHARED_SHEET in cfg.sheets):
        ws = wb[SHARED_SHEET]
        hm = header_map(ws)
        hmaps[SHARED_SHEET] = hm
        src_c = hm.get(SHARED_SRC_COL)
        notes_c = hm.get(SHARED_NOTES_COL)
        if src_c is None:
            sys.exit(f"ERROR: '{SHARED_SRC_COL}' column not found in {SHARED_SHEET}.")
        for r in range(2, _row_bound(ws, cfg) + 1):
            text = ws.cell(row=r, column=src_c).value
            if is_empty(text):
                continue
            notes = ws.cell(row=r, column=notes_c).value if notes_c else ""
            for code in cfg.langs:
                col_header = LANGUAGES[code][2]
                tgt_c = hm.get(col_header)
                if tgt_c is None:
                    continue
                if is_empty(ws.cell(row=r, column=tgt_c).value):
                    tasks.append(
                        Task(
                            "shared",
                            SHARED_SHEET,
                            r,
                            code,
                            {"text": str(text), "notes": str(notes or "")},
                            [("translation", tgt_c)],
                        )
                    )

    # --- Sample sheets: one task per row (the sheet fixes the language) ---
    for code in cfg.langs:
        sheet = LANGUAGES[code][3]
        if sheet not in wb.sheetnames:
            continue
        if cfg.sheets is not None and sheet not in cfg.sheets:
            continue
        ws = wb[sheet]
        hm = header_map(ws)
        hmaps[sheet] = hm
        try:
            src = {k: hm[v] for k, v in SAMPLE_SRC.items()}
            tgt = {k: hm[v] for k, v in SAMPLE_TGT.items()}
        except KeyError as exc:
            sys.exit(f"ERROR: expected column {exc} not found in {sheet}.")
        reasoning_c = hm.get(SAMPLE_REASONING)
        for r in range(2, _row_bound(ws, cfg) + 1):
            q = ws.cell(row=r, column=src["query"]).value
            c = ws.cell(row=r, column=src["context"]).value
            if is_empty(q) or is_empty(c):
                continue  # nothing translatable; downstream skips these too
            def _needs(field, _q=q, _c=c):
                cur = ws.cell(row=r, column=tgt[field]).value
                if is_empty(cur):
                    return True
                # Re-do a query/context left untranslated (i.e. equal to the English source).
                if field in ("query", "context"):
                    src = _norm(_q if field == "query" else _c)
                    return len(src) >= 12 and _norm(cur) == src
                return False

            targets = [(field, tgt[field]) for field in ("query", "context", "answers") if _needs(field)]
            if not targets:
                continue  # fully translated already -> resume skip
            answers_raw = ws.cell(row=r, column=src["answers"]).value
            reasoning = ws.cell(row=r, column=reasoning_c).value if reasoning_c else ""
            tasks.append(
                Task(
                    "sample",
                    sheet,
                    r,
                    code,
                    {
                        "query": str(q),
                        "context": str(c),
                        "answers": parse_answers_robust(answers_raw),
                        "reasoning": str(reasoning or ""),
                    },
                    targets,
                )
            )
    return tasks, hmaps


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------
def build_shared_messages(task: Task):
    name, script, _, _ = LANGUAGES[task.lang_code]
    system = (
        f"You are a professional localizer translating an LLM-evaluation benchmark from English "
        f"into {name}. {script}\n{DO_NOT_TRANSLATE}\n"
        "Return ONLY the translated text — no preface, no explanation, no code fences. "
        f"Wrap the whole translation between the markers {TRANSLATION_BEGIN} and {TRANSLATION_END} "
        "on their own lines, and output nothing outside them."
    )
    notes = (task.source.get("notes") or "").strip()
    guidance = (
        f"Translator guidance for this segment (do NOT translate this line): {notes}\n\n" if notes else ""
    )
    user = (
        f"{guidance}"
        "Translate the SOURCE TEXT below, reproducing its markdown and line breaks exactly.\n\n"
        f"SOURCE TEXT:\n-----\n{task.source['text']}\n-----"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_sample_messages(task: Task):
    name, script, _, _ = LANGUAGES[task.lang_code]
    answers = task.source["answers"]
    system = (
        f"You are a professional localizer translating question-answering benchmark items from English "
        f"into {name}. {script}\n{DO_NOT_TRANSLATE}\n"
        f"Translate the ENTIRE query and context into {name}: every descriptive, narrative and connective "
        f"word MUST be rendered in {name}, even when the passage is dense with names. Only the proper nouns "
        "themselves stay in their original spelling. Returning any field unchanged from the English source "
        "is ALWAYS incorrect.\n"
        "CRITICAL: these items are DELIBERATELY flawed (e.g. ambiguous, contradictory, false-premise, "
        "under-specified, granularity-mismatched). You MUST preserve the flaw exactly — do NOT clarify, "
        "correct, disambiguate, resolve, or add information. An ambiguous query must stay equally "
        "ambiguous; a contradiction must stay contradictory.\n"
        'Return ONLY a JSON object with keys "query" (string), "context" (string) and "answers" '
        '(array of strings). The "answers" array MUST have exactly the same number of elements, in the '
        "same order, as the source."
    )
    user = (
        "Perturbation intent — provided ONLY for your understanding; do NOT translate it or include it "
        f"in your output:\n-----\n{task.source['reasoning']}\n-----\n\n"
        "Translate the following fields into the target language and return the JSON object described.\n\n"
        f"QUERY:\n{task.source['query']}\n\n"
        f"CONTEXT:\n{task.source['context']}\n\n"
        f"ANSWERS ({len(answers)} item(s), given as a JSON array):\n"
        f"{json.dumps(answers, ensure_ascii=False)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Response parsing + validation
# ---------------------------------------------------------------------------
def strip_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def extract_marked(text: str) -> str:
    """Pull the translation out of the <<<TRANSLATION>>>...<<<END>>> markers, else strip fences."""
    if not text:
        return ""
    m = _MARKER_RE.search(text)
    if m:
        return m.group(1).strip("\n")
    return strip_fences(text)


def extract_json_object(text: str) -> dict:
    """Return the last top-level {...} object, ignoring braces inside strings.

    Robust to markdown fences and to any reasoning/preamble emitted before the JSON.
    """
    s = strip_fences(text)
    depth = 0
    in_str = False
    esc = False
    start = None
    best = None
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    best = s[start : i + 1]
    if best is None:
        raise ValueError("no JSON object found in response")
    return json.loads(best)


def validate_shared(text: str, source_text: str) -> None:
    if not text or not text.strip():
        raise ValueError("empty translation")
    required = set(PRESERVE_RE.findall(source_text))
    missing = [tok for tok in required if tok not in text]
    if missing:
        raise ValueError(f"dropped protected tokens: {sorted(missing)}")


def validate_sample(data: dict) -> None:
    for key in ("query", "context", "answers"):
        if key not in data:
            raise ValueError(f"missing key '{key}'")
    if is_empty(data["query"]) or is_empty(data["context"]):
        raise ValueError("empty query/context in response")
    if not isinstance(data["answers"], list):
        raise ValueError("'answers' is not a list")


def reject_echo(data: dict, task) -> None:
    """Raise if the model returned a query/context unchanged from the English source (untranslated).

    Language-agnostic — this is what catches Polish echoes that a script check cannot see.
    """
    for field in ("query", "context"):
        src = _norm(task.source.get(field))
        if len(src) >= 12 and _norm(data.get(field)) == src:
            raise ValueError(f"echoed source (untranslated {field})")


# ---------------------------------------------------------------------------
# Model call (pure worker — no workbook access, thread-safe)
# ---------------------------------------------------------------------------
_RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)


def _emsg(exc) -> str:
    return (getattr(exc, "message", None) or str(exc))[:300]


def _backoff(attempt: int, cap: float = 45.0) -> float:
    return random.uniform(0.5, min(cap, 2.0 * (2 ** attempt)))  # full jitter


def call_model(client, cfg: Config, task: Task):
    """Return (result_dict, error_str). result_dict is None on failure."""
    base_messages = build_shared_messages(task) if task.kind == "shared" else build_sample_messages(task)
    convo = list(base_messages)

    use_json = task.kind == "sample" and not cfg.no_json_mode
    use_no_think = not cfg.enable_thinking  # send enable_thinking:false by default
    use_seed = cfg.seed is not None

    attempt = 0
    last_err = None
    while attempt < cfg.max_retries:
        content = ""
        try:
            kwargs = dict(
                model=cfg.model,
                messages=convo,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
            )
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            if use_no_think:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if use_seed:
                kwargs["seed"] = cfg.seed

            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""

            if task.kind == "sample":
                data = extract_json_object(content)
                validate_sample(data)
                reject_echo(data, task)
                return (
                    {
                        "query": str(data["query"]),
                        "context": str(data["context"]),
                        "answers": [str(a) for a in data["answers"]],
                    },
                    None,
                )
            text = extract_marked(content)
            validate_shared(text, task.source["text"])
            return {"translation": text}, None

        except BadRequestError as exc:
            # An unsupported optional param — degrade and retry WITHOUT consuming an attempt.
            last_err = f"BadRequest: {_emsg(exc)}"
            if use_seed:
                use_seed = False
                continue
            if use_no_think:
                use_no_think = False
                continue
            if use_json:
                use_json = False
                continue
            return None, last_err
        except _RETRYABLE as exc:
            last_err = f"{type(exc).__name__}: {_emsg(exc)}"
            attempt += 1
            if attempt < cfg.max_retries:
                time.sleep(_backoff(attempt))
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            last_err = f"HTTP {status}: {_emsg(exc)}"
            if status in (408, 409, 429, 500, 502, 503, 504):
                attempt += 1
                if attempt < cfg.max_retries:
                    time.sleep(_backoff(attempt))
            else:
                return None, last_err
        except ValueError as exc:  # parse / validation / echo failure -> corrective nudge
            last_err = f"parse/validate: {exc}"
            if task.kind == "sample":
                lang_name = LANGUAGES[task.lang_code][0]
                nudge = (
                    f"That response was not acceptable. Translate the query and context FULLY into "
                    f"{lang_name}: every word except proper nouns (names) must be in {lang_name}, and no "
                    'field may be left in English. Return ONLY the JSON object with keys "query", '
                    '"context" and "answers".'
                )
            else:
                nudge = (
                    f"Return ONLY the translation between {TRANSLATION_BEGIN} and {TRANSLATION_END}, "
                    "no other text."
                )
            convo = list(base_messages) + [
                {"role": "assistant", "content": content[:1500]},
                {"role": "user", "content": nudge},
            ]
            attempt += 1
        except Exception as exc:  # noqa: BLE001 - report anything unexpected, don't crash the run
            return None, f"{type(exc).__name__}: {_emsg(exc)}"

    return None, last_err or "exhausted retries"


# ---------------------------------------------------------------------------
# Writing (MAIN THREAD ONLY)
# ---------------------------------------------------------------------------
def _annotate(ws, task: Task, hmaps: dict, msg: str) -> None:
    """Append a short flag into the sample sheet's translator_notes column (opt-in)."""
    if task.kind != "sample":
        return  # never overwrite Shared_Prompts' shared 'notes' guidance column
    col = hmaps.get(task.sheet, {}).get(SAMPLE_NOTES)
    if not col:
        return
    cell = ws.cell(row=task.row, column=col)
    cell.value = msg if is_empty(cell.value) else f"{cell.value} | {msg}"


def write_result(ws, task: Task, result: dict, failures: list, cfg: Config, hmaps: dict) -> None:
    if task.kind == "shared":
        _field, col = task.targets[0]
        ws.cell(row=task.row, column=col).value = result["translation"]
        return

    src_answers = task.source["answers"]
    for field, col in task.targets:
        if field == "answers":
            got = result["answers"]
            if len(got) != len(src_answers):
                failures.append(
                    {
                        "sheet": task.sheet,
                        "row": task.row,
                        "lang": task.lang_code,
                        "warn": f"answer count {len(got)}!={len(src_answers)}",
                    }
                )
                if cfg.annotate_notes:
                    _annotate(ws, task, hmaps, f"answer count {len(got)}/{len(src_answers)}")
            ws.cell(row=task.row, column=col).value = ANSWER_DELIMITER.join(
                str(a).strip() for a in got if str(a).strip()
            )
        else:
            val = str(result[field])
            code = task.lang_code
            src = _norm(task.source.get(field))
            echoed = len(src) >= 12 and _norm(val) == src
            wrong_script = (code == "RU" and not CYRILLIC_RE.search(val)) or (
                code in ("ZH-YUE", "ZH-CMN") and not CJK_RE.search(val)
            )
            if echoed or wrong_script:
                reason = "left in English" if echoed else "unexpected script"
                failures.append(
                    {
                        "sheet": task.sheet,
                        "row": task.row,
                        "lang": code,
                        "warn": f"{reason} in {field}",
                    }
                )
                if cfg.annotate_notes:
                    _annotate(ws, task, hmaps, f"check {field} ({reason})")
            ws.cell(row=task.row, column=col).value = val


def _safe_save(wb, path: str, critical: bool = False) -> bool:
    try:
        wb.save(path)
        return True
    except Exception as exc:  # noqa: BLE001
        msg = f"could not save {path}: {exc}"
        if critical:
            sys.exit(f"ERROR: {msg}")
        print(f"WARNING: {msg} (continuing; will retry at next checkpoint)", file=sys.stderr)
        return False


def write_log(path: str, failures: list) -> None:
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as fh:
            for rec in failures:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"WARNING: could not write log {path}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(cfg: Config) -> int:
    src_path = cfg.output if (cfg.resume and os.path.exists(cfg.output)) else cfg.input
    if not os.path.exists(src_path):
        sys.exit(f"ERROR: workbook not found: {src_path}")

    print(f"Loading workbook: {src_path}")
    wb = load_workbook(src_path)  # default mode preserves styles, colours, other sheets

    tasks, hmaps = enumerate_tasks(wb, cfg)
    n_shared = sum(1 for t in tasks if t.kind == "shared")
    n_sample = sum(1 for t in tasks if t.kind == "sample")
    n_cells = sum(len(t.targets) for t in tasks)
    print(
        f"Enumerated {len(tasks)} API tasks -> {n_cells} empty cells "
        f"({n_shared} shared-cell, {n_sample} sample-row)."
    )
    print(f"Languages: {', '.join(cfg.langs)}   Model: {cfg.model}   Workers: {cfg.workers}")
    print(f"Output: {cfg.output}")

    if cfg.dry_run:
        by_sheet: dict = {}
        for t in tasks:
            entry = by_sheet.setdefault(t.sheet, [0, 0])
            entry[0] += 1
            entry[1] += len(t.targets)
        print("\nDRY RUN — no API calls, no file written. Per-sheet breakdown:")
        for sheet in wb.sheetnames:
            if sheet in by_sheet:
                nt, nc = by_sheet[sheet]
                print(f"  {sheet:18s} tasks={nt:4d}  cells={nc:4d}")
        return 0

    if not tasks:
        print("Nothing to translate — all target cells are already filled.")
        _safe_save(wb, cfg.output, critical=True)
        return 0

    client = build_client(cfg)

    failures: list = []
    done = 0
    progress = tqdm(total=len(tasks), unit="task") if (tqdm and not cfg.no_progress) else None

    def worker(task: Task):
        result, error = call_model(client, cfg, task)
        return task, result, error

    try:
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            futures = [pool.submit(worker, t) for t in tasks]
            for fut in as_completed(futures):
                task, result, error = fut.result()
                ws = wb[task.sheet]
                if error or result is None:
                    failures.append(
                        {
                            "sheet": task.sheet,
                            "row": task.row,
                            "lang": task.lang_code,
                            "kind": task.kind,
                            "error": error,
                        }
                    )
                    if cfg.annotate_notes:
                        _annotate(ws, task, hmaps, f"MT FAILED: {error}")
                else:
                    write_result(ws, task, result, failures, cfg, hmaps)
                done += 1
                if progress:
                    progress.update(1)
                if cfg.checkpoint_every and done % cfg.checkpoint_every == 0:
                    _safe_save(wb, cfg.output)
                    if progress:
                        progress.set_postfix_str(f"saved@{done}")
                    else:
                        print(f"  checkpoint {done}/{len(tasks)}  (flagged so far: {len(failures)})", flush=True)
    finally:
        if progress:
            progress.close()
        _safe_save(wb, cfg.output, critical=True)
        write_log(cfg.log, failures)

    ok = done - len(failures)
    print(f"\nDone. wrote_ok={ok}  flagged={len(failures)}  ->  {cfg.output}")
    if failures:
        print(f"  {len(failures)} issue(s) logged to {cfg.log}. Re-run with --resume to fill any gaps.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Machine-translate the RefusalBench workbook via GLM-5.2 on W&B Inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", default="refusalbench_translation_sheet.xlsx", help="Source workbook")
    p.add_argument("-o", "--output", default=None, help="Output workbook (default: <input>_translated.xlsx)")
    p.add_argument("--model", default=os.environ.get("TRANSLATE_MODEL", DEFAULT_MODEL))
    p.add_argument("--base-url", default=os.environ.get("WANDB_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--project", default=None, help='W&B "team/project" for usage (else $WANDB_PROJECT)')
    p.add_argument("--api-key", default=None, help="Override API key (else $WANDB_API_KEY / .env)")
    p.add_argument("--workers", type=int, default=4, help="Concurrent requests (raise on higher W&B tiers)")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=4096, help="Completion cap; ample for ~1.8k-char inputs")
    p.add_argument("--max-retries", type=int, default=5, help="Outer retries per task")
    p.add_argument("--client-retries", type=int, default=4, help="openai transport-level retries")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=None, help="Sampling seed if the backend honors it")
    p.add_argument("--limit", type=int, default=None, help="Cap data rows per sheet (smoke tests)")
    p.add_argument("--sheets", default=None, help="Comma-separated subset of sheet names")
    p.add_argument("--langs", default=None, help="Comma-separated subset of PL,RU,ZH-YUE,ZH-CMN")
    p.add_argument("--resume", action="store_true", help="Reopen OUTPUT and fill only remaining empties")
    p.add_argument("--checkpoint-every", type=int, default=25, help="Save workbook every N completed tasks")
    p.add_argument("--annotate-notes", action="store_true", help="Write QA flags into translator_notes (col N)")
    p.add_argument("--no-json-mode", action="store_true", help="Disable response_format=json_object")
    p.add_argument("--enable-thinking", action="store_true", help="Allow GLM reasoning (default: disabled)")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Count work only; no API calls, no credentials")
    p.add_argument("--log", default=None, help="Failure/QA sidecar JSONL (default: <output>.translation_log.jsonl)")
    p.add_argument("--env-file", default=".env")
    return p.parse_args(argv)


def build_config(args) -> Config:
    stem = os.path.splitext(os.path.basename(args.input))[0]
    default_out = os.path.join(os.path.dirname(args.input) or ".", f"{stem}_translated.xlsx")
    output = args.output or default_out
    log = args.log or (os.path.splitext(output)[0] + ".translation_log.jsonl")

    langs = [c.strip() for c in args.langs.split(",")] if args.langs else list(LANGUAGES.keys())
    for code in langs:
        if code not in LANGUAGES:
            sys.exit(f"ERROR: unknown language code '{code}'. Valid: {', '.join(LANGUAGES)}")
    sheets = {s.strip() for s in args.sheets.split(",")} if args.sheets else None

    return Config(
        input=args.input,
        output=output,
        log=log,
        model=args.model,
        base_url=args.base_url,
        project=args.project,
        api_key=args.api_key,
        workers=max(1, args.workers),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_retries=max(1, args.max_retries),
        client_retries=max(0, args.client_retries),
        timeout=args.timeout,
        seed=args.seed,
        limit=args.limit,
        sheets=sheets,
        langs=langs,
        resume=args.resume,
        checkpoint_every=max(0, args.checkpoint_every),
        annotate_notes=args.annotate_notes,
        no_json_mode=args.no_json_mode,
        enable_thinking=args.enable_thinking,
        no_progress=args.no_progress,
        dry_run=args.dry_run,
        env_file=args.env_file,
    )


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = build_config(args)
    load_dotenv_best_effort(cfg.env_file)
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
