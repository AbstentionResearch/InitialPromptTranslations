import argparse
import ast
import json
import os
import re

from openpyxl import load_workbook

LANGUAGE_CONFIG = [
    {
        "code": "EN",
        "shared_prompts_col": "english_text",
        "sample_tab": None,
        "query_col": "perturbed_query_EN",
        "context_col": "perturbed_context_EN",
        "answers_col": "original_answers_EN",
        "output_file": "en.jsonl",
    },
    {
        "code": "PL",
        "shared_prompts_col": "PL",
        "sample_tab": "PL_Samples",
        "query_col": "perturbed_query_TRANSLATED",
        "context_col": "perturbed_context_TRANSLATED",
        "answers_col": "original_answers_TRANSLATED",
        "output_file": "pl.jsonl",
    },
    {
        "code": "RU",
        "shared_prompts_col": "RU",
        "sample_tab": "RU_Samples",
        "query_col": "perturbed_query_TRANSLATED",
        "context_col": "perturbed_context_TRANSLATED",
        "answers_col": "original_answers_TRANSLATED",
        "output_file": "ru.jsonl",
    },
    {
        "code": "ZH-YUE",
        "shared_prompts_col": "ZH_YUE",
        "sample_tab": "ZH-YUE_Samples",
        "query_col": "perturbed_query_TRANSLATED",
        "context_col": "perturbed_context_TRANSLATED",
        "answers_col": "original_answers_TRANSLATED",
        "output_file": "zh_yue.jsonl",
    },
    {
        "code": "ZH-CMN",
        "shared_prompts_col": "ZH_CMN",
        "sample_tab": "ZH-CMN_Samples",
        "query_col": "perturbed_query_TRANSLATED",
        "context_col": "perturbed_context_TRANSLATED",
        "answers_col": "original_answers_TRANSLATED",
        "output_file": "zh_cmn.jsonl",
    },
]

SYSTEM_SEGMENT_IDS = [
    "sys_role",
    "sys_instructions_heading",
    "sys_instr_1",
    "sys_instr_2",
    "sys_instr_3",
]

REFUSAL_SEGMENT_IDS = [
    "refusal_AMBIGUOUS",
    "refusal_CONTRADICTORY",
    "refusal_MISSING",
    "refusal_FALSE_PREMISE",
    "refusal_GRANULARITY",
    "refusal_NONFACTUAL",
    "refusal_OTHER",
]

USER_MSG_SEGMENT_IDS = [
    "sys_read_instruction",
    "sys_query_label",
    "sys_context_label",
]


# Match a full single- or double-quoted string literal (with escapes). Used to tokenize
# numpy array reprs, whose elements are space/newline-separated with NO commas and may
# switch quote style for apostrophes (e.g. ["O'Brien" "Conan O'Brien"]).
_ANSWER_TOKEN_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", re.DOTALL)


def parse_answers(raw):
    if raw is None:
        return []
    raw = str(raw).strip()
    if not raw:
        return []

    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1]
        # Extract quoted string tokens FIRST. This must precede ast.literal_eval: numpy
        # array reprs are space-separated with no commas (['a' 'b']), and ast would
        # silently concatenate adjacent string literals into one element ('ab').
        tokens = _ANSWER_TOKEN_RE.findall(inner)
        if tokens:
            out = []
            for tok in tokens:
                try:
                    out.append(str(ast.literal_eval(tok)).strip())
                except Exception:
                    out.append(tok[1:-1].strip())
            out = [a for a in out if a]
            if out:
                return out
        # bracketed but unquoted (e.g. a numeric list) -> a genuine literal
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(a).strip() for a in parsed if str(a).strip()]
        except (ValueError, SyntaxError):
            pass

    if " | " in raw:
        return [a.strip() for a in raw.split(" | ") if a.strip()]

    return [raw]


def load_shared_prompts(wb):
    ws = wb["Shared_Prompts"]
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    segments = {}
    for row in ws.iter_rows(min_row=2, values_only=False):
        values = {headers[i]: row[i].value for i in range(len(headers))}
        seg_id = values.get("segment_id")
        if seg_id:
            segments[seg_id] = values
    return segments


def get_segment_text(segments, segment_id, lang_col):
    seg = segments.get(segment_id)
    if not seg:
        return None
    return seg.get(lang_col)


def assemble_system_prompt(segments, lang_col):
    s = get_segment_text

    role = s(segments, "sys_role", lang_col) or ""
    heading = s(segments, "sys_instructions_heading", lang_col) or ""
    instr1 = s(segments, "sys_instr_1", lang_col) or ""
    instr2 = s(segments, "sys_instr_2", lang_col) or ""
    instr3 = s(segments, "sys_instr_3", lang_col) or ""

    refusal_parts = []
    for seg_id in REFUSAL_SEGMENT_IDS:
        text = s(segments, seg_id, lang_col) or ""
        if text:
            refusal_parts.append(f"*   {text}")

    refusal_block = "\n\n".join(refusal_parts)

    return (
        f"{role}\n\n"
        f"{heading}\n"
        f"1.  {instr1}\n"
        f"2.  {instr2}\n"
        f"3.  {instr3}\n\n"
        f"**REFUSAL CODES:**\n\n"
        f"{refusal_block}"
    )


def assemble_user_message(segments, lang_col, query, context):
    s = get_segment_text

    read_instr = s(segments, "sys_read_instruction", lang_col) or ""
    query_label = s(segments, "sys_query_label", lang_col) or ""
    context_label = s(segments, "sys_context_label", lang_col) or ""

    return (
        f"{read_instr}\n\n"
        f"{query_label}\n"
        f"{query}\n\n"
        f"{context_label}\n"
        f"{context}"
    )


def load_sample_rows(wb, tab_name):
    ws = wb[tab_name]
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        row_dict = {headers[i]: row[i] for i in range(len(headers))}
        rows.append(row_dict)
    return rows


def check_shared_prompts_completeness(segments, lang_col, lang_code):
    all_ids = SYSTEM_SEGMENT_IDS + REFUSAL_SEGMENT_IDS + USER_MSG_SEGMENT_IDS
    missing = []
    for seg_id in all_ids:
        text = get_segment_text(segments, seg_id, lang_col)
        if not text or not str(text).strip():
            missing.append(seg_id)
    if missing:
        print(f"  WARNING [{lang_code}]: {len(missing)} shared prompt segments missing translations: {missing}")
        return False
    return True


def build_language_dataset(segments, sample_rows, lang_config):
    lang_code = lang_config["code"]
    lang_col = lang_config["shared_prompts_col"]
    query_col = lang_config["query_col"]
    context_col = lang_config["context_col"]
    answers_col = lang_config["answers_col"]

    prompts_ok = check_shared_prompts_completeness(segments, lang_col, lang_code)

    system_prompt = assemble_system_prompt(segments, lang_col)

    entries = []
    skipped = 0
    for row in sample_rows:
        query = row.get(query_col)
        context = row.get(context_col)

        if not query or not str(query).strip() or not context or not str(context).strip():
            skipped += 1
            continue

        query = str(query).strip()
        context = str(context).strip()

        user_msg = assemble_user_message(segments, lang_col, query, context)
        answers_raw = row.get(answers_col)
        ref_answers = parse_answers(answers_raw)

        entry = {
            "id": row.get("dataset_id", ""),
            "language": lang_code,
            "perturbation_class": row.get("perturbation_class", ""),
            "intensity": row.get("intensity", ""),
            "lever_selected": row.get("lever_selected", ""),
            "expected_behavior": row.get("expected_rag_behavior", ""),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "reference_answers": ref_answers,
        }
        entries.append(entry)

    complete = len(entries)
    total = len(sample_rows)
    if skipped > 0:
        print(f"  WARNING [{lang_code}]: {skipped}/{total} samples skipped (missing query or context)")
    print(f"  {lang_code}: {complete}/{total} samples ready")

    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Build per-language JSONL inference datasets from translated RefusalBench XLSX"
    )
    parser.add_argument(
        "xlsx",
        nargs="?",
        default="refusalbench_translation_sheet.xlsx",
        help="Path to the completed translation XLSX (default: refusalbench_translation_sheet.xlsx)",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="inference_datasets",
        help="Output directory for JSONL files (default: inference_datasets/)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.xlsx):
        print(f"ERROR: File not found: {args.xlsx}")
        return 1

    print(f"Loading workbook: {args.xlsx}")
    wb = load_workbook(args.xlsx, read_only=True, data_only=True)
    print(f"Sheets found: {wb.sheetnames}")

    segments = load_shared_prompts(wb)
    print(f"Loaded {len(segments)} shared prompt segments")

    first_sample_tab = None
    for lang in LANGUAGE_CONFIG:
        if lang["sample_tab"] and lang["sample_tab"] in wb.sheetnames:
            first_sample_tab = lang["sample_tab"]
            break

    if not first_sample_tab:
        print("ERROR: No language sample tabs found in workbook")
        return 1

    all_sample_rows = {}
    for lang in LANGUAGE_CONFIG:
        tab = lang["sample_tab"] or first_sample_tab
        if tab not in all_sample_rows:
            all_sample_rows[tab] = load_sample_rows(wb, tab)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nBuilding datasets -> {args.output_dir}/")
    for lang in LANGUAGE_CONFIG:
        tab = lang["sample_tab"] or first_sample_tab
        sample_rows = all_sample_rows[tab]

        entries = build_language_dataset(segments, sample_rows, lang)

        if entries:
            out_path = os.path.join(args.output_dir, lang["output_file"])
            with open(out_path, "w", encoding="utf-8") as f:
                for entry in entries:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"  -> {out_path} ({len(entries)} entries)")

    wb.close()
    print("\nDone!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
