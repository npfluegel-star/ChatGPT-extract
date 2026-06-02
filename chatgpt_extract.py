#!/usr/bin/env python3
"""
chatgpt_extract.py

Parse a ChatGPT data export (.zip or conversations.json) and produce
LLM-ready context files. Memory-bounded: streams one conversation at a time.

Optional deps (degrade gracefully if missing):
  pip install ijson tiktoken
"""

import argparse
import csv
import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import IO, Iterator

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

try:
    import ijson  # type: ignore
    _HAS_IJSON = True
except ImportError:
    _HAS_IJSON = False
    print(
        "WARNING: ijson not installed — falling back to json.load. "
        "Peak memory will equal the full file size.",
        file=sys.stderr,
    )

try:
    import tiktoken  # type: ignore
    _enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))

    _HAS_TIKTOKEN = True
except ImportError:
    _HAS_TIKTOKEN = False

    def count_tokens(text: str) -> int:  # type: ignore[misc]
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Content extraction
# ---------------------------------------------------------------------------

def _coerce_parts(parts) -> str:
    """Flatten a list of str/dict parts into a single string."""
    pieces: list[str] = []
    for p in parts or []:
        if isinstance(p, str):
            pieces.append(p)
        elif isinstance(p, dict):
            for key in ("text", "content", "value"):
                v = p.get(key)
                if isinstance(v, str) and v:
                    pieces.append(v)
                    break
    return "\n".join(t for t in pieces if t)


def extract_text(content: dict | None) -> str:
    """Return the text body of a message content block, or '' if not extractable."""
    if not content:
        return ""
    ct = content.get("content_type", "")

    if ct == "text":
        return _coerce_parts(content.get("parts", []))
    if ct == "code":
        return content.get("text") or ""
    if ct in ("multimodal_text",):
        return _coerce_parts(content.get("parts", []))
    if ct == "user_editable_context":
        up = content.get("user_profile") or ""
        ui = content.get("user_instructions") or ""
        return (str(up) + "\n" + str(ui)).strip()
    if ct == "tool_use":
        return ""

    # Generic fallback
    t = content.get("text")
    if isinstance(t, str) and t:
        return t
    return _coerce_parts(content.get("parts", []))


def is_custom_instructions(content: dict | None) -> bool:
    return bool(content) and content.get("content_type") == "user_editable_context"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Thread reconstruction
# ---------------------------------------------------------------------------

def reconstruct_thread(mapping: dict, current_node: str) -> list[dict]:
    """
    Walk from current_node to root via .parent, then reverse.
    Produces the canonical active branch, ignoring edit/regeneration siblings.
    """
    path: list[dict] = []
    seen: set[str] = set()
    node_id: str | None = current_node
    while node_id:
        if node_id in seen:
            break
        seen.add(node_id)
        node = mapping.get(node_id)
        if node is None:
            break
        path.append(node)
        node_id = node.get("parent")
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def stream_conversations(fp: IO[bytes]) -> Iterator[dict]:
    """Yield one conversation dict at a time from a binary file-like object."""
    if _HAS_IJSON:
        yield from ijson.items(fp, "item")
    else:
        data = json.load(fp)
        yield from data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_timestamp(ts) -> str:
    if ts is None:
        return ""
    try:
        return datetime.datetime.fromtimestamp(
            float(ts), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%d")
    except Exception:
        return str(ts)


def safe_filename(title: str, max_len: int = 60) -> str:
    return "".join(c if c.isalnum() or c in " -_" else "_" for c in title)[:max_len].strip("_").strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract ChatGPT export into LLM-ready context files."
    )
    parser.add_argument("input", help="Path to export .zip or conversations.json")
    parser.add_argument(
        "--out", default="chatgpt_extract",
        help="Output directory (default: ./chatgpt_extract/)",
    )
    parser.add_argument(
        "--token-budget", type=int, default=6000,
        help="Max tokens per user-corpus chunk file (default: 6000)",
    )
    parser.add_argument(
        "--include-assistant", action="store_true",
        help="Include assistant messages in the corpus (default: user only)",
    )
    parser.add_argument(
        "--full-transcripts", action="store_true",
        help="Write per-conversation markdown to transcripts/ (off by default)",
    )
    parser.add_argument(
        "--progress-every", type=int, default=100,
        help="Print progress every N conversations (default: 100)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_dir = out_dir / "user_corpus"
    corpus_dir.mkdir(exist_ok=True)

    transcripts_dir = None
    if args.full_transcripts:
        transcripts_dir = out_dir / "transcripts"
        transcripts_dir.mkdir(exist_ok=True)

    # --- Open source ---
    zip_file = None
    if input_path.suffix.lower() == ".zip":
        zip_file = zipfile.ZipFile(input_path, "r")
        names = zip_file.namelist()
        conv_entries = [n for n in names if n.endswith("conversations.json")]
        if not conv_entries:
            sys.exit("Error: conversations.json not found inside the .zip")
        conv_entry = conv_entries[0]
        if any(n.endswith("user.json") for n in names):
            print("Note: user.json found in archive (not used by this tool).")
        fp: IO[bytes] = zip_file.open(conv_entry)
    else:
        fp = open(input_path, "rb")  # noqa: SIM115

    # --- Mutable accumulators ---
    custom_blocks: list[tuple[str, str]] = []  # (conv_title, text)
    seen_custom: set[str] = set()
    index_rows: list[dict] = []

    chunk_texts: list[str] = []
    chunk_tokens: int = 0
    chunks_written: int = 0

    def flush_chunk() -> None:
        nonlocal chunks_written, chunk_tokens
        if not chunk_texts:
            return
        chunks_written += 1
        path = corpus_dir / f"chunk_{chunks_written:04d}.txt"
        path.write_text("\n\n---\n\n".join(chunk_texts), encoding="utf-8")
        chunk_texts.clear()
        chunk_tokens = 0

    total_convs = 0
    total_user_msgs = 0
    total_tokens = 0

    # --- Stream and process ---
    for conv in stream_conversations(fp):
        total_convs += 1

        title = str(conv.get("title") or "Untitled").strip()
        create_time = conv.get("create_time")
        update_time = conv.get("update_time")
        mapping: dict = conv.get("mapping") or {}
        current_node: str = conv.get("current_node") or ""

        if not current_node or not mapping:
            index_rows.append({
                "title": title,
                "create_date": fmt_timestamp(create_time),
                "update_date": fmt_timestamp(update_time),
                "message_count": 0,
                "first_user_message": "",
            })
            if total_convs % args.progress_every == 0:
                print(f"  [{total_convs} conversations | {total_user_msgs} user messages]")
            continue

        thread = reconstruct_thread(mapping, current_node)

        msg_count = 0
        first_user_msg = ""
        transcript_lines: list[str] = [f"# {title}\n"]

        for node in thread:
            msg = node.get("message")
            if not msg:
                continue

            role: str = (msg.get("author") or {}).get("role") or "unknown"
            content: dict = msg.get("content") or {}

            # Custom instructions: collect and dedupe, exclude from corpus
            if is_custom_instructions(content):
                text = extract_text(content)
                if text:
                    h = hashlib.md5(text.encode("utf-8")).hexdigest()
                    if h not in seen_custom:
                        seen_custom.add(h)
                        custom_blocks.append((title, text))
                continue

            text = extract_text(content)
            if not text:
                continue

            msg_count += 1

            if transcripts_dir:
                transcript_lines.append(f"## {role}\n\n{text}\n")

            # Corpus: user always, assistant only with flag; skip system/tool
            add_to_corpus = role == "user" or (role == "assistant" and args.include_assistant)
            if add_to_corpus:
                if role == "user":
                    total_user_msgs += 1
                    if not first_user_msg:
                        first_user_msg = text[:200].replace("\n", " ")
                tokens = count_tokens(text)
                total_tokens += tokens
                if chunk_tokens + tokens > args.token_budget and chunk_texts:
                    flush_chunk()
                chunk_texts.append(text)
                chunk_tokens += tokens

        index_rows.append({
            "title": title,
            "create_date": fmt_timestamp(create_time),
            "update_date": fmt_timestamp(update_time),
            "message_count": msg_count,
            "first_user_message": first_user_msg,
        })

        # Write transcript immediately so we don't hold it in memory
        if transcripts_dir and msg_count > 0:
            fname = safe_filename(title) or "untitled"
            tpath = transcripts_dir / f"{total_convs:05d}_{fname}.md"
            tpath.write_text("\n".join(transcript_lines), encoding="utf-8")

        if total_convs % args.progress_every == 0:
            print(f"  [{total_convs} conversations | {total_user_msgs} user messages]")

    # Flush any remaining corpus text
    flush_chunk()

    fp.close()
    if zip_file:
        zip_file.close()

    # --- Write custom_instructions.md ---
    ci_path = out_dir / "custom_instructions.md"
    with ci_path.open("w", encoding="utf-8") as f:
        f.write("# Custom Instructions / User-Editable Context\n\n")
        if not custom_blocks:
            f.write("_None found._\n")
        else:
            for i, (conv_title, text) in enumerate(custom_blocks, 1):
                f.write(f"## Block {i}\n\n")
                f.write(f"_Source conversation: {conv_title}_\n\n")
                f.write(text)
                f.write("\n\n---\n\n")

    # --- Write index.csv ---
    index_path = out_dir / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["title", "create_date", "update_date", "message_count", "first_user_message"],
        )
        writer.writeheader()
        writer.writerows(index_rows)

    # --- Summary ---
    token_note = "" if _HAS_TIKTOKEN else " (approx, install tiktoken for exact counts)"
    print("\n=== Summary ===")
    print(f"Conversations processed  : {total_convs}")
    print(f"User messages            : {total_user_msgs}")
    print(f"Total corpus tokens      : {total_tokens}{token_note}")
    print(f"Corpus chunk files       : {chunks_written}")
    print(f"Custom instruction blocks: {len(custom_blocks)}")
    print(f"\nOutput: {out_dir.resolve()}/")
    print(f"  {ci_path.name}")
    print(f"  {index_path.name}")
    print(f"  user_corpus/  ({chunks_written} files)")
    if transcripts_dir:
        print(f"  transcripts/  ({total_convs} files)")


if __name__ == "__main__":
    main()
