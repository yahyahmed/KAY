import re
import os
import json
import glob
from collections import defaultdict
from langchain_ollama import ChatOllama

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_FILE = "KAY_markdown_1770/kay_1770_all.md"
CHUNKS_DIR = "gazette_chunks"
META_DIR = "metadata_results"
FINAL_OUTPUT = "Structured_Gazette_Hybrid.md"

OLLAMA_MODEL = "gemini-3-flash-preview:cloud"
ALLOWED_CATEGORIES = [
    "DECREE",
    "CABINET_DECISION",
    "MINISTERIAL_DECISION",
    "COURT_RULING",
    "TECHNICAL_STANDARD",
    "NOTICE",
    "UNCATEGORIZED"
]

llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

# ==========================================
# OCR / PAGE NOISE CLEANING (NEW)
# ==========================================
def clean_ocr_lines(lines):
    cleaned = []
    for ln in lines:
        s = ln.strip()

        # Drop empty lines
        if not s:
            continue

        # Drop standalone page numbers
        if re.fullmatch(r"\d{1,4}", s):
            continue

        # Drop gazette headers
        if re.search(r"الكويت\s+اليوم\s+العدد\s+\d+", s):
            continue

        # Drop page markers
        if re.search(r"صفحة\s*\d+", s):
            continue

        # Remove zero-width / BOM characters
        s = re.sub(r"[\u200B-\u200D\uFEFF]", "", s)

        cleaned.append(s)

    return cleaned

# ==========================================
# RULE-BASED ANCHORS
# ==========================================
ANCHORS = [
    (r'مرسوم\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "DECREE"),

    (r'قرار\s+مجلس\s+الوزراء\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "CABINET_DECISION"),
    (r'مجلس\s+الوزراء', "CABINET_DECISION"),

    (r'قرار\s+وزاري\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "MINISTERIAL_DECISION"),
    (r'وزارة\s+[^\n]{2,40}\s+.*?(?:قرار|تقرر|يقرر)', "MINISTERIAL_DECISION"),
    (r'مجلس\s+إدارة|الهيئة\s+العامة|الجهاز\s+المركزي', "MINISTERIAL_DECISION"),

    (r'المحكمة\s+الدستورية|حكمت\s+المحكمة|قضت\s+المحكمة', "COURT_RULING"),

    (r'(?:ISO|GSO|IEC|مواصفة\s+قياسية)', "TECHNICAL_STANDARD"),

    (r'إعلان|تعلن\s+وزارة|يعلن\s+الجهاز|تنويه|للعلم', "NOTICE"),
]

def detect_anchor(line):
    for pattern, cat in ANCHORS:
        m = re.search(pattern, line)
        if m:
            ref = f"{m.group(1)}/{m.group(2)}" if len(m.groups()) >= 2 else "N/A"
            return cat, ref
    return "UNCATEGORIZED", "N/A"

# ==========================================
# STEP 1: CHUNK CREATION
# ==========================================
def run_splitter():
    os.makedirs(CHUNKS_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    raw_lines = open(INPUT_FILE, encoding="utf-8").read().splitlines()
    lines = clean_ocr_lines(raw_lines)

    chunks = []
    current = {"category": "UNCATEGORIZED", "ref": "N/A", "lines": [], "idx": 0}

    for line in lines:
        cat, ref = detect_anchor(line)
        if cat != "UNCATEGORIZED":
            if current["lines"]:
                chunks.append(current)
            current = {
                "category": cat,
                "ref": ref,
                "lines": [line],
                "idx": len(chunks)
            }
        else:
            current["lines"].append(line)

    if current["lines"]:
        chunks.append(current)

    for c in chunks:
        md_path = f"{CHUNKS_DIR}/chunk_{c['idx']:03d}.md"
        json_path = f"{META_DIR}/chunk_{c['idx']:03d}.json"

        open(md_path, "w", encoding="utf-8").write("\n".join(c["lines"]))
        json.dump({
            "chunk_index": c["idx"],
            "rule_category": c["category"],
            "ref_number": c["ref"],
            "processed": False
        }, open(json_path, "w", encoding="utf-8"), indent=2)

    print(f"✔ Created {len(chunks)} chunks")

# ==========================================
# STEP 2: LLM ENRICHMENT
# ==========================================
def analyze_chunk_with_llm(text, suggested_category):
    text = "\n".join(text.splitlines()[:100])

    prompt = f"""
You are analyzing an official Arabic legal document chunk from a government gazette.

You have TWO REQUIRED TASKS:

1) CATEGORY VERIFICATION
- Review the Arabic text carefully.
- Decide whether the suggested category is correct.
- If incorrect, replace it with the best allowed category.
- Infer authority from context.
- Do NOT default to UNCATEGORIZED unless unavoidable.

2) SUMMARY
- Write ONE short, clear English sentence summarizing the document.

Suggested category: {suggested_category}

Allowed categories:
{', '.join(ALLOWED_CATEGORIES)}

Return EXACTLY this JSON and nothing else:
{{
  "final_category": "<allowed category>",
  "summary_en": "<one short English sentence>"
}}

Arabic Text:
{text}
""".strip()

    try:
        resp = llm.invoke(prompt)
        data = json.loads(re.search(r"\{.*\}", resp.content, re.DOTALL).group())
    except Exception:
        data = {
            "final_category": suggested_category,
            "summary_en": text.splitlines()[0][:150] if text else ""
        }

    if data.get("final_category") not in ALLOWED_CATEGORIES:
        data["final_category"] = suggested_category

    return data

def run_llm_enrichment():
    files = sorted(glob.glob(f"{CHUNKS_DIR}/*.md"))

    for f in files:
        idx = re.search(r'chunk_(\d+)', f).group(1)
        meta_path = f"{META_DIR}/chunk_{idx}.json"
        meta = json.load(open(meta_path))

        if meta["processed"]:
            continue

        text = open(f, encoding="utf-8").read()
        llm_data = analyze_chunk_with_llm(text, meta["rule_category"])

        meta.update(llm_data)
        meta["processed"] = True
        meta["mismatch"] = meta["rule_category"] != meta["final_category"]

        json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=2)
        print(f"✔ Chunk {idx} → {meta['final_category']}")

# ==========================================
# TABLE HEADER DEDUPLICATION (FINAL ONLY)
# ==========================================
def dedupe_table_headers(text):
    lines = text.splitlines()
    out = []
    last = None
    for ln in lines:
        norm = ln.strip()
        if "|" in norm and norm == last:
            continue
        out.append(ln)
        last = norm
    return "\n".join(out)

# ==========================================
# STEP 3: FINAL ASSEMBLY
# ==========================================
def run_assembly():
    sections = defaultdict(list)

    for mf in glob.glob(f"{META_DIR}/*.json"):
        meta = json.load(open(mf))
        md_path = f"{CHUNKS_DIR}/chunk_{meta['chunk_index']:03d}.md"
        if os.path.exists(md_path):
            sections[meta["final_category"]].append(
                open(md_path, encoding="utf-8").read()
            )

    with open(FINAL_OUTPUT, "w", encoding="utf-8") as out:
        out.write("# KUWAIT OFFICIAL GAZETTE – HYBRID STRUCTURED\n\n")
        out.write("## TABLE OF CONTENTS\n")
        for cat in ALLOWED_CATEGORIES:
            out.write(f"- {cat} ({len(sections[cat])})\n")

        for cat in ALLOWED_CATEGORIES:
            if sections[cat]:
                out.write(f"\n# SECTION: {cat}\n{'='*45}\n\n")
                for text in sections[cat]:
                    if cat == "TECHNICAL_STANDARD":
                        text = dedupe_table_headers(text)
                    out.write(text + "\n\n---\n\n")

    print(f"✔ Final document created: {FINAL_OUTPUT}")

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    run_splitter()
    run_llm_enrichment()
    run_assembly()


#----------------------------------------------------------------------------------------------
# import re
# import os
# import json
# import glob
# from collections import defaultdict
# from langchain_ollama import ChatOllama

# # ==========================================
# # CONFIGURATION
# # ==========================================
# INPUT_FILE = "KAY_markdown_1768/kay_1768_all.md"
# CHUNKS_DIR = "gazette_chunks"
# META_DIR = "metadata_results"
# FINAL_OUTPUT = "Structured_Gazette_Hybrid.md"

# OLLAMA_MODEL = "gemini-3-flash-preview:cloud"
# ALLOWED_CATEGORIES = [
#     "DECREE",
#     "CABINET_DECISION",
#     "MINISTERIAL_DECISION",
#     "COURT_RULING",
#     "TECHNICAL_STANDARD",
#     "NOTICE",
#     "UNCATEGORIZED"
# ]

# llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

# # ==========================================
# # RULE-BASED ANCHORS
# # ==========================================
# ANCHORS = [
#     (r'مرسوم\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "DECREE"),

#     (r'قرار\s+مجلس\s+الوزراء\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "CABINET_DECISION"),
#     (r'مجلس\s+الوزراء', "CABINET_DECISION"),

#     (r'قرار\s+وزاري\s+رقم\s*\(?(\d+)\)?\s+لسنة\s+(\d+)', "MINISTERIAL_DECISION"),
#     (r'وزارة\s+[^\n]{2,40}\s+.*?(?:قرار|تقرر|يقرر)', "MINISTERIAL_DECISION"),
#     (r'مجلس\s+إدارة|الهيئة\s+العامة|الجهاز\s+المركزي', "MINISTERIAL_DECISION"),

#     (r'المحكمة\s+الدستورية|حكمت\s+المحكمة|قضت\s+المحكمة', "COURT_RULING"),

#     (r'(?:ISO|GSO|IEC|مواصفة\s+قياسية)', "TECHNICAL_STANDARD"),

#     (r'إعلان|تعلن\s+وزارة|يعلن\s+الجهاز|تنويه|للعلم', "NOTICE"),
# ]

# def detect_anchor(line):
#     for pattern, cat in ANCHORS:
#         m = re.search(pattern, line)
#         if m:
#             ref = f"{m.group(1)}/{m.group(2)}" if len(m.groups()) >= 2 else "N/A"
#             return cat, ref
#     return "UNCATEGORIZED", "N/A"

# # ==========================================
# # STEP 1: CHUNK CREATION
# # ==========================================
# def run_splitter():
#     os.makedirs(CHUNKS_DIR, exist_ok=True)
#     os.makedirs(META_DIR, exist_ok=True)

#     lines = open(INPUT_FILE, encoding="utf-8").read().splitlines()
#     chunks = []
#     current = {"category": "UNCATEGORIZED", "ref": "N/A", "lines": [], "idx": 0}

#     for line in lines:
#         cat, ref = detect_anchor(line)
#         if cat != "UNCATEGORIZED":
#             if current["lines"]:
#                 chunks.append(current)
#             current = {
#                 "category": cat,
#                 "ref": ref,
#                 "lines": [line],
#                 "idx": len(chunks)
#             }
#         else:
#             current["lines"].append(line)

#     if current["lines"]:
#         chunks.append(current)

#     for c in chunks:
#         md_path = f"{CHUNKS_DIR}/chunk_{c['idx']:03d}.md"
#         json_path = f"{META_DIR}/chunk_{c['idx']:03d}.json"

#         open(md_path, "w", encoding="utf-8").write("\n".join(c["lines"]))
#         json.dump({
#             "chunk_index": c["idx"],
#             "rule_category": c["category"],
#             "ref_number": c["ref"],
#             "processed": False
#         }, open(json_path, "w", encoding="utf-8"), indent=2)

#     print(f"✔ Created {len(chunks)} chunks")

# # ==========================================
# # STEP 2: LLM ENRICHMENT
# # ==========================================
# def analyze_chunk_with_llm(text, suggested_category):
#     text = "\n".join(text.splitlines()[:100])

#     prompt = f"""
# You are analyzing an official Arabic legal document chunk from a government gazette.

# You have TWO REQUIRED TASKS:

# 1) CATEGORY VERIFICATION
# - Review the Arabic text carefully.
# - Decide whether the suggested category is correct.
# - If incorrect, replace it with the best allowed category.
# - Infer authority from context.
# - Do NOT default to UNCATEGORIZED unless unavoidable.

# 2) SUMMARY
# - Write ONE short, clear English sentence summarizing the document.

# Suggested category: {suggested_category}

# Allowed categories:
# {', '.join(ALLOWED_CATEGORIES)}

# Return EXACTLY this JSON and nothing else:
# {{
#   "final_category": "<allowed category>",
#   "summary_en": "<one short English sentence>"
# }}

# Arabic Text:
# {text}
# """.strip()

#     try:
#         resp = llm.invoke(prompt)
#         data = json.loads(re.search(r"\{.*\}", resp.content, re.DOTALL).group())
#     except Exception:
#         data = {
#             "final_category": suggested_category,
#             "summary_en": text.splitlines()[0][:150] if text else ""
#         }

#     if data.get("final_category") not in ALLOWED_CATEGORIES:
#         data["final_category"] = suggested_category

#     return data

# def run_llm_enrichment():
#     files = sorted(glob.glob(f"{CHUNKS_DIR}/*.md"))

#     for f in files:
#         idx = re.search(r'chunk_(\d+)', f).group(1)
#         meta_path = f"{META_DIR}/chunk_{idx}.json"
#         meta = json.load(open(meta_path))

#         if meta["processed"]:
#             continue

#         text = open(f, encoding="utf-8").read()
#         llm_data = analyze_chunk_with_llm(text, meta["rule_category"])

#         meta.update(llm_data)
#         meta["processed"] = True
#         meta["mismatch"] = meta["rule_category"] != meta["final_category"]

#         json.dump(meta, open(meta_path, "w", encoding="utf-8"), indent=2)
#         print(f"✔ Chunk {idx} → {meta['final_category']}")

# # ==========================================
# # FINAL CLEANING HELPERS (NEW)
# # ==========================================
# def clean_noise(text):
#     patterns = [
#         r"الكويت\s+اليوم\s+العدد\s+\d+\s+السنة\s+[\u0600-\u06FF\s]+",
#         r"صفحة\s+رقم\s+\d+",
#         r"(الأحد|الاثنين|الثلاثاء|الأربعاء|الخميس|الجمعة|السبت)\s+\d+.*?م",
#         r"[\u200B-\u200D\uFEFF]"
#     ]
#     for p in patterns:
#         text = re.sub(p, "", text)

#     lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
#     return "\n".join(lines)

# def dedupe_repeated_table_headers(text):
#     lines = text.splitlines()
#     cleaned = []
#     last = None

#     for ln in lines:
#         norm = ln.strip()
#         if "|" in norm and norm == last:
#             continue
#         cleaned.append(ln)
#         last = norm

#     return "\n".join(cleaned)

# # ==========================================
# # STEP 3: FINAL ASSEMBLY
# # ==========================================
# def run_assembly():
#     sections = defaultdict(list)
#     print("Assembling chunks")

#     for mf in glob.glob(f"{META_DIR}/*.json"):
#         meta = json.load(open(mf))
#         md_path = f"{CHUNKS_DIR}/chunk_{meta['chunk_index']:03d}.md"
#         if os.path.exists(md_path):
#             sections[meta["final_category"]].append(
#                 open(md_path, encoding="utf-8").read()
#             )

#     with open(FINAL_OUTPUT, "w", encoding="utf-8") as out:
#         out.write("# KUWAIT OFFICIAL GAZETTE – HYBRID STRUCTURED\n\n")
#         out.write("## TABLE OF CONTENTS\n")
#         for cat in ALLOWED_CATEGORIES:
#             out.write(f"- {cat} ({len(sections[cat])})\n")

#         for cat in ALLOWED_CATEGORIES:
#             if sections[cat]:
#                 out.write(f"\n# SECTION: {cat}\n{'='*45}\n\n")
#                 for text in sections[cat]:
#                     text = clean_noise(text)
#                     if cat == "TECHNICAL_STANDARD":
#                         text = dedupe_repeated_table_headers(text)
#                     out.write(text + "\n\n---\n\n")

#     print(f"✔ Final document created: {FINAL_OUTPUT}")

# # ==========================================
# # EXECUTION
# # ==========================================
# if __name__ == "__main__":
#     run_splitter()
#     run_llm_enrichment()
#     run_assembly()

