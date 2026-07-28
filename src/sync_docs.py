"""
Automatic Google Doc sync for the research changelog.
=====================================================

Parses ``docs/LOG.md`` into discrete entries and appends any that have not yet
been pushed to the live Google Doc, so the research advisor-facing document
stays current without manual copy-paste.

The sync is **append-only and idempotent**: each entry is keyed by its ``##``
heading, and already-synced headings are recorded in ``docs/.sync_state.json``.
Re-running the script is therefore safe and pushes nothing new.

First-time setup
----------------
1. In Google Cloud Console create (or reuse) a project and enable the
   **Google Docs API**.
2. Create an OAuth 2.0 Client ID of type **Desktop app**.
3. Download the JSON and save it as ``credentials/client_secret.json``.
4. Run the one-time interactive consent flow::

       python src/sync_docs.py --auth

   This opens a browser, and writes a refresh token to
   ``credentials/token.json``. Both files are gitignored.

After that, plain ``python src/sync_docs.py`` runs non-interactively and is
safe to call from a hook or a CI step.

Usage
-----
    python src/sync_docs.py --status      # show what would be pushed
    python src/sync_docs.py --dry-run     # render the payload, push nothing
    python src/sync_docs.py               # push new entries
    python src/sync_docs.py --all         # re-push every entry (rebuild)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

#: Target research Google Doc. Override with --doc-id or HAZARD_DOC_ID.
DEFAULT_DOC_ID = "1bTt6nxX0rmhd_2e6C1cFmOSUrPG0Xm2V1uvtmGjbamI"

#: Docs API needs write access to the single target document.
SCOPES = ["https://www.googleapis.com/auth/documents"]

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "docs" / "LOG.md"
STATE_PATH = REPO_ROOT / "docs" / ".sync_state.json"
CRED_DIR = REPO_ROOT / "credentials"
CLIENT_SECRET_PATH = CRED_DIR / "client_secret.json"
TOKEN_PATH = CRED_DIR / "token.json"

SETUP_HINT = f"""
Google credentials are not set up yet.

  1. Enable the Google Docs API in a Google Cloud project.
  2. Create an OAuth 2.0 Client ID (type: Desktop app).
  3. Save the downloaded JSON as:
         {CLIENT_SECRET_PATH}
  4. Run the one-time consent flow:
         python src/sync_docs.py --auth

Until then, `--dry-run` and `--status` work offline and will show exactly what
would be pushed.
""".strip()


# --------------------------------------------------------------------------
# Changelog parsing
# --------------------------------------------------------------------------


@dataclass
class LogEntry:
    """One ``## ``-delimited changelog entry."""

    heading: str
    body: str

    @property
    def key(self) -> str:
        """Stable identity for the entry, derived from its heading."""
        return hashlib.sha256(self.heading.strip().encode("utf-8")).hexdigest()[:16]

    @property
    def content_hash(self) -> str:
        """Hash of the full entry, used to detect post-sync edits."""
        payload = (self.heading + "\n" + self.body).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def as_text(self) -> str:
        return f"{self.heading}\n{self.body}".rstrip() + "\n"


def parse_log(markdown: str) -> list[LogEntry]:
    """Split changelog markdown into entries on ``## `` headings.

    Content before the first ``## `` heading is treated as preamble (title,
    format notes) and is never synced.
    """
    entries: list[LogEntry] = []
    heading: Optional[str] = None
    buffer: list[str] = []

    for line in markdown.splitlines():
        if line.startswith("## "):
            if heading is not None:
                entries.append(LogEntry(heading, "\n".join(buffer).strip()))
            heading = line[3:].strip()
            buffer = []
        elif heading is not None:
            buffer.append(line)

    if heading is not None:
        entries.append(LogEntry(heading, "\n".join(buffer).strip()))
    return entries


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"doc_id": None, "synced": {}}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"warning: {STATE_PATH.name} is corrupt; treating as empty",
              file=sys.stderr)
        return {"doc_id": None, "synced": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def pending_entries(entries: Sequence[LogEntry], state: dict,
                    force_all: bool) -> list[LogEntry]:
    """Entries not yet pushed, oldest-first so the Doc reads chronologically.

    LOG.md is newest-first (entries are prepended), but a document that is
    appended to must receive them oldest-first to end up in reading order.
    """
    if force_all:
        return list(reversed(entries))

    synced = state.get("synced", {})
    fresh = [e for e in entries if e.key not in synced]

    for entry in entries:
        record = synced.get(entry.key)
        if record and record.get("content_hash") != entry.content_hash:
            print(
                f"note: entry {entry.heading!r} was edited after it was synced. "
                f"Append-only sync will not rewrite it in the Doc; use --all to "
                f"rebuild from scratch.",
                file=sys.stderr,
            )
    return list(reversed(fresh))


# --------------------------------------------------------------------------
# Google Docs transport
# --------------------------------------------------------------------------


def get_credentials(allow_interactive: bool):
    """Load cached OAuth credentials, refreshing or minting them as needed."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
        return creds

    if not allow_interactive:
        raise RuntimeError(
            "no valid cached token. Run `python src/sync_docs.py --auth` once to "
            "complete the browser consent flow."
        )

    if not CLIENT_SECRET_PATH.exists():
        raise FileNotFoundError(SETUP_HINT)

    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET_PATH), SCOPES)
    creds = flow.run_local_server(port=0)
    CRED_DIR.mkdir(parents=True, exist_ok=True)
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    try:  # best-effort hardening; POSIX only
        os.chmod(TOKEN_PATH, 0o600)
    except OSError:
        pass
    print(f"Authorised. Token cached at {TOKEN_PATH}")
    return creds


def build_service(creds):
    from googleapiclient.discovery import build

    return build("docs", "v1", credentials=creds, cache_discovery=False)


def render_payload(entries: Sequence[LogEntry]) -> str:
    """Flatten entries into the plain-text block appended to the Doc."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"\n--- synced from docs/LOG.md on {stamp} ---\n\n"]
    for entry in entries:
        parts.append(entry.as_text())
        parts.append("\n")
    return "".join(parts)


def build_requests(payload: str, entries: Sequence[LogEntry],
                   insert_index: int) -> list[dict]:
    """One insertText plus bold styling for each entry heading.

    All styling indices are computed against the single insertion point, which
    is valid because the batch applies the insert before the style updates and
    no later request shifts earlier text.
    """
    requests: list[dict] = [
        {"insertText": {"location": {"index": insert_index}, "text": payload}}
    ]

    for entry in entries:
        # Locate this heading within the payload to derive its absolute range.
        offset = payload.find(entry.heading)
        if offset < 0:
            continue
        start = insert_index + offset
        end = start + len(entry.heading)
        requests.append(
            {
                "updateTextStyle": {
                    "range": {"startIndex": start, "endIndex": end},
                    "textStyle": {
                        "bold": True,
                        "fontSize": {"magnitude": 13, "unit": "PT"},
                    },
                    "fields": "bold,fontSize",
                }
            }
        )
    return requests


def append_to_doc(service, doc_id: str, entries: Sequence[LogEntry]) -> int:
    """Append entries to the end of the document body. Returns chars written."""
    doc = service.documents().get(documentId=doc_id).execute()
    content = doc.get("body", {}).get("content", [])
    # The body always ends with a newline that cannot be written past, so the
    # valid insertion point is one index before the final endIndex.
    end_index = content[-1]["endIndex"] - 1 if content else 1

    payload = render_payload(entries)
    requests = build_requests(payload, entries, end_index)
    service.documents().batchUpdate(
        documentId=doc_id, body={"requests": requests}
    ).execute()
    return len(payload)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sync docs/LOG.md entries into the research Google Doc.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--doc-id", default=os.environ.get("HAZARD_DOC_ID", DEFAULT_DOC_ID),
                   help="target Google Doc id")
    p.add_argument("--log", type=Path, default=LOG_PATH, help="changelog path")
    p.add_argument("--all", action="store_true",
                   help="re-push every entry, ignoring sync state")
    p.add_argument("--dry-run", action="store_true",
                   help="print the payload without contacting Google")
    p.add_argument("--status", action="store_true",
                   help="list synced and pending entries, then exit")
    p.add_argument("--auth", action="store_true",
                   help="run the one-time interactive OAuth consent flow")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.log.exists():
        print(f"error: changelog not found at {args.log}", file=sys.stderr)
        return 1

    entries = parse_log(args.log.read_text(encoding="utf-8"))
    if not entries:
        print(f"No '## ' entries found in {args.log}. Nothing to sync.")
        return 0

    state = load_state()
    queue = pending_entries(entries, state, args.all)

    if args.status:
        synced = state.get("synced", {})
        print(f"Changelog : {args.log}")
        print(f"Doc id    : {args.doc_id}")
        print(f"Entries   : {len(entries)} total, {len(synced)} synced, "
              f"{len(queue)} pending\n")
        for entry in entries:
            mark = "sent" if entry.key in synced else "PENDING"
            print(f"  [{mark:>7}] {entry.heading}")
        return 0

    if not queue:
        print(f"Up to date: all {len(entries)} entries already synced to "
              f"{args.doc_id}.")
        return 0

    print(f"{len(queue)} entry(ies) pending sync to doc {args.doc_id}:")
    for entry in queue:
        print(f"  - {entry.heading}")

    if args.dry_run:
        print("\n--- payload (dry run, nothing sent) ---")
        print(render_payload(queue))
        return 0

    try:
        creds = get_credentials(allow_interactive=args.auth)
        service = build_service(creds)
        written = append_to_doc(service, args.doc_id, queue)
    except FileNotFoundError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - surface API errors verbatim
        print(f"\nerror: Google Docs sync failed: {exc}", file=sys.stderr)
        return 3

    stamp = datetime.now().isoformat(timespec="seconds")
    state["doc_id"] = args.doc_id
    synced = state.setdefault("synced", {})
    for entry in queue:
        synced[entry.key] = {
            "heading": entry.heading,
            "content_hash": entry.content_hash,
            "synced_at": stamp,
        }
    save_state(state)

    print(f"\nAppended {len(queue)} entry(ies) ({written} chars) to the Google Doc.")
    print(f"https://docs.google.com/document/d/{args.doc_id}/edit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
