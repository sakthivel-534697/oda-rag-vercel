import csv
import re
import time
import requests

VERCEL_INGEST_URL = "https://oda-rag-vercel.vercel.app/api/ingest"
CSV_FILE_PATH = r"C:\Users\SakthivelBoopathy\CX\Learning\KbFullDump.csv"


def split_dense_policies(title: str, category: str, content: str, max_chunk_chars: int = 850) -> list[str]:
    # 1. Remove "Back to Top" noise and normalize non-breaking spaces (\xa0) to regular spaces
    cleaned = content.replace('\xa0', ' ').strip()
    cleaned = re.sub(r'\s*Back to Top\s*', '\n', cleaned)

    # 2. Split before "Something Policy:" (with colon)
    normalized = re.sub(r'(?<!^)(?<!\n)([A-Z][a-zA-Z0-9\s&-]{2,40}Policy:)', r'\n\1', cleaned)

    # 3. Split before ALL-CAPS FAQ questions ending in '?'
    normalized = re.sub(r'\s{2,}([A-Z0-9\s,\'\"-]{10,}\?)', r'\n\1', normalized)

    # 4. Split before "<Vendor Name> Return Policy" entries (separated by 2+ spaces)
    normalized = re.sub(r'\s{2,}([A-Za-z0-9®™&\'. -]{2,45}\s+Return Policy\b)', r'\n\1', normalized)

    segments = [seg.strip() for seg in normalized.split('\n') if seg.strip()]
    has_valid_category = category and category.lower() != "no category"
    prefix = f"[{title} - {category}] " if has_valid_category else f"[{title}] "
    chunks = []
    current_chunk = ""

    for seg in segments:
        # Collapse extra internal spaces inside a single segment for cleaner tokens
        seg = re.sub(r'\s{2,}', ' | ', seg)

        # Hard-wrap fallback (breaks at period first, otherwise last space—never mid-word)
        while len(seg) > max_chunk_chars:
            split_idx = seg.rfind(". ", 0, max_chunk_chars)
            if split_idx == -1:
                split_idx = seg.rfind(" ", 0, max_chunk_chars)
            if split_idx <= 0:
                split_idx = max_chunk_chars
            else:
                split_idx += 1

            if current_chunk:
                chunks.append(prefix + current_chunk.strip())
                current_chunk = ""
            chunks.append(prefix + seg[:split_idx].strip())
            seg = seg[split_idx:].strip()

        if current_chunk and len(current_chunk) + len(seg) + 2 > max_chunk_chars:
            chunks.append(prefix + current_chunk.strip())
            current_chunk = seg
        else:
            current_chunk = f"{current_chunk}\n{seg}".strip() if current_chunk else seg

    if current_chunk:
        chunks.append(prefix + current_chunk.strip())

    return chunks


def post_batch_with_retry(batch: list[dict], max_retries: int = 3) -> None:
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(VERCEL_INGEST_URL, json={"docs": batch}, timeout=45)
            if not resp.ok:
                print(f"  Server response ({resp.status_code}): {resp.text}")
                resp.raise_for_status()
            return
        except requests.RequestException as err:
            if attempt == max_retries:
                raise
            wait_sec = attempt * 2
            print(f"  Retry {attempt}/{max_retries} after error ({err}) — waiting {wait_sec}s...")
            time.sleep(wait_sec)


def ingest_csv():
    all_docs = []

    # utf-8-sig handles Excel's UTF-8 BOM if present; fallback to cp1252 if exported from older Windows Excel
    try:
        with open(CSV_FILE_PATH, mode="r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    except UnicodeDecodeError:
        with open(CSV_FILE_PATH, mode="r", encoding="cp1252", newline="") as f:
            rows = list(csv.DictReader(f))

    for row_idx, row in enumerate(rows, start=1):
        article_id = (row.get("ID") or "").strip()
        title = (row.get("Title") or "").strip()
        category = (row.get("Categories") or "").strip()
        locale = (row.get("Locale") or "").strip()
        modified = (row.get("Modified") or "").strip()
        content = (row.get("Content") or "").strip()

        if not content:
            continue

        row_chunks = split_dense_policies(title, category, content)
        for chunk_idx, chunk in enumerate(row_chunks):
            all_docs.append({
                "text": chunk,
                "metadata": {
                    "article_id": article_id,
                    "title": title,
                    "category": category,
                    "locale": locale,
                    "modified": modified,
                    "row_index": row_idx,
                    "chunk_index": chunk_idx
                }
            })

    if not all_docs:
        print("No valid rows found in CSV.")
        return

    print(f"Parsed {len(rows)} CSV rows into {len(all_docs)} clean chunks.")
    print("Sample chunk 1:", all_docs[0]["text"][:200] + "...")

    # Batches of 10 prevent Qdrant Cloud Inference batch limits and Vercel 10s timeouts
    batch_size = 10
    total_batches = (len(all_docs) + batch_size - 1) // batch_size

    for i in range(0, len(all_docs), batch_size):
        batch = all_docs[i : i + batch_size]
        batch_num = (i // batch_size) + 1
        post_batch_with_retry(batch)
        print(f"Batch {batch_num}/{total_batches}: Ingested {min(i + batch_size, len(all_docs))}/{len(all_docs)} chunks")
        time.sleep(0.3)

    print("CSV Knowledge Base ingestion complete!")


if __name__ == "__main__":
    ingest_csv()
