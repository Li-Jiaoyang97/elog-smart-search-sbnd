#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
show_entry_pipeline.py
----------------------
Print every stage an ECL entry passes through on its way into Qdrant, so a
difference between "what the logbook shows" and "what the index holds" can be
pinned to one stage.

The stages, in the order the CronJob runs them:

    1. raw XML          ECL.get_entry()        -> GET /xml_get?e=<id>
    2. sanitized XML    _sanitize_xml()        (only if --show-sanitized)
    3. parsed dict      ElogFetcher.get_entry()  -> subject/logs/categories/text
    4. combined         main text + comment text
    5. cleaned          TextProcessor.process_text()
    6. embedded text    run_update.entry_to_text()   <- exactly what is embedded
    7. payload          what entry_to_point() would store, minus the vector

Stage 6 is imported from run_update, not reimplemented, so this cannot drift
from what the updater actually does.

No model is loaded unless --embed is passed: TextProcessor's text methods never
touch self.model, so the instance is created without running __init__.

Credentials: ECL_USERNAME / ECL_PASSWORD, else run_update's defaults (pwd.txt).

Usage:
    python DebugScripts/show_entry_pipeline.py 11
    python DebugScripts/show_entry_pipeline.py 11 45266 --show-sanitized
    python DebugScripts/show_entry_pipeline.py 11 --compare-qdrant
    python DebugScripts/show_entry_pipeline.py 11 --embed        # needs MODEL_PATH

In the cluster (same image as the CronJob):
    oc debug cronjob/elog-search-updater
    cd /app/ElogSemanticSearch && python DebugScripts/show_entry_pipeline.py 11
"""

import os
import sys
import json
import argparse

ELOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ELOG_DIR)

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

from run_update import entry_to_text, USERNAME, PASSWORD
from DataFetch.ElogFetcherQdrant import ElogFetcher, _sanitize_xml
from DataFetch.text_to_vector import TextProcessor


def rule(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def body(text, limit):
    if text is None:
        print("(None)")
        return
    text = str(text)
    print(text if limit <= 0 or len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more chars]")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ids', nargs='+', type=int, help='ECL entry IDs')
    ap.add_argument('--limit', type=int, default=2000,
                    help='Truncate each stage to this many chars (0 = no limit).')
    ap.add_argument('--show-sanitized', action='store_true',
                    help='Also print the XML after _sanitize_xml(), to see what it rewrites.')
    ap.add_argument('--compare-qdrant', action='store_true',
                    help='Also print the text currently stored in Qdrant for this ID.')
    ap.add_argument('--qdrant-host', default=os.environ.get('QDRANT_HOST', 'localhost'))
    ap.add_argument('--collection', default=os.environ.get('COLLECTION_NAME', ''))
    ap.add_argument('--embed', action='store_true',
                    help='Load MODEL_PATH and report the vector it would produce.')
    ap.add_argument('-u', '--username', default=os.environ.get('ECL_USERNAME', USERNAME))
    ap.add_argument('-p', '--password', default=os.environ.get('ECL_PASSWORD', PASSWORD))
    args = ap.parse_args()

    if args.embed:
        model_path = os.environ.get('MODEL_PATH')
        if not model_path:
            sys.exit("--embed needs MODEL_PATH set to the embedding model directory.")
        processor = TextProcessor(model_name=model_path)
    else:
        # Text-only run: augment_*/clean_*/process_text never read self.model,
        # so skip __init__ rather than spend ~2 GB and 10 s loading weights.
        processor = TextProcessor.__new__(TextProcessor)

    fetcher = ElogFetcher()
    print(f"ECL base_url: {fetcher.base_url}")
    if not fetcher.create_authenticated_session(args.username, args.password):
        sys.exit("ECL authentication failed.")

    qclient = None
    if args.compare_qdrant:
        from qdrant_client import QdrantClient
        if not args.collection:
            sys.exit("--compare-qdrant needs --collection or COLLECTION_NAME.")
        qclient = QdrantClient(host=args.qdrant_host, port=6333)

    for eid in args.ids:
        rule(f"ENTRY {eid}  —  stage 1: raw XML from /xml_get")
        raw = fetcher.ecl.get_entry(entry_id=eid)
        print(f"[{len(raw or '')} chars]")
        body(raw, args.limit)

        if args.show_sanitized:
            clean_xml = _sanitize_xml(raw)
            rule(f"ENTRY {eid}  —  stage 2: after _sanitize_xml()  "
                 f"[{len(raw or '')} -> {len(clean_xml)} chars]")
            body(clean_xml, args.limit)

        entry = fetcher.get_entry(eid)
        rule(f"ENTRY {eid}  —  stage 3: parsed dict")
        if entry is None:
            print("ECL has no entry at this ID (a genuine gap). Skipping the rest.")
            continue
        for k, v in entry.items():
            if k == 'text':
                print(f"  text: [{len(v)} chars] {v[:200]!r}")
            elif k == 'comments':
                print(f"  comments: {len(v)} comment(s)")
            else:
                print(f"  {k}: {v!r}")

        main_text = entry.get('text', '')
        comments_text = " ".join(c.get('text', '') for c in entry.get('comments', []))
        combined = f"{main_text} {comments_text}".strip()
        rule(f"ENTRY {eid}  —  stage 4: main text + comments  [{len(combined)} chars]")
        body(combined, args.limit)

        cleaned = processor.process_text(combined)
        rule(f"ENTRY {eid}  —  stage 5: process_text()  [{len(cleaned)} chars]")
        body(cleaned, args.limit)

        embedded = entry_to_text(entry, processor)
        rule(f"ENTRY {eid}  —  stage 6: THE TEXT THAT GETS EMBEDDED  [{len(embedded)} chars]")
        body(embedded, args.limit)
        print(f"\nsubject present in embedded text: {'Subject:' in embedded}")

        rule(f"ENTRY {eid}  —  stage 7: payload that would be stored")
        print(json.dumps({
            'subject': entry.get('subject', ''),
            'top_category': entry.get('top_category', ''),
            'subcategory': entry.get('subcategory', ''),
            'creation_date': entry.get('creation_date', ''),
            'text': f"<the {len(embedded)} chars above>",
        }, indent=2))

        if args.embed:
            vec = processor.generate_embeddings(embedded)
            print(f"\nvector: dim={len(vec)} first5={[round(float(x), 4) for x in vec[:5]]}")

        if qclient is not None:
            rule(f"ENTRY {eid}  —  what Qdrant holds right now")
            got = qclient.retrieve(collection_name=args.collection, ids=[eid], with_payload=True)
            if not got:
                print("not in the collection")
            else:
                stored = got[0].payload or {}
                stored_text = stored.get('text') or ''
                print(f"  subject: {stored.get('subject', '')!r}")
                print(f"  text: [{len(stored_text)} chars] subject present: {'Subject:' in stored_text}")
                body(stored_text, args.limit)
                if stored_text != embedded:
                    print("\n*** stored text differs from what a fetch produces today ***")


if __name__ == '__main__':
    main()
