"""Measure the index: build time, queries per second, recall vs. speed.

    python3 performance.py                         # every saved IVF build for MiniLM
    python3 performance.py --build 32 64 216       # first build IVF with these list counts
    python3 performance.py --out performance_report.md      # custom Markdown report path

For each IVF build and each probe setting, compared with brute force on the
same vectors and the same queries (from eval_questions.csv / eval_questions):

    recall@k     share of brute force's exact top k that IVF also returned
                 (microvector.recall_at_k): what the speed costs
    QPS          index searches per second. Query embedding is done once up
                 front and excluded, so this measures the index alone
    comparisons  dot products per query (brute force: one per chunk)

Build times come from index_builds. Results go to the bench_results table
and are written to performance_report.md next to this file.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import time

from db import connect
from index import build_ivf, load_brute, load_ivf
from microvector import recall_at_k
from rag import DEFAULT_CONFIG, DEFAULT_PROBE, make_embedder, resolve_model

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_CSV = os.path.join(HERE, "eval_questions.csv")
PROBES = (1, 2, 4, 8, 16, 32)


def load_questions(con, path: str = QUESTIONS_CSV) -> None:
    """Replace the eval_questions table with the CSV's contents, checking
    that every relevant doc_id exists in documents."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    known = {r[0] for r in con.execute("SELECT doc_id FROM documents").fetchall()}
    records, problems, no_author = [], [], []
    for r in rows:
        doc_ids = [d.strip() for d in r["relevant_doc_ids"].split(";") if d.strip()]
        unknown = [d for d in doc_ids if d not in known]
        if not doc_ids or unknown:
            problems.append(f"{r['q_id']}: unknown or missing doc ids {unknown or doc_ids}")
        if not r["author"].strip():
            no_author.append(r["q_id"])
        records.append((r["q_id"], r["question"], doc_ids,
                        r["author"].strip() or "own", r.get("answer_pattern") or None))
    if problems:
        raise SystemExit("eval_questions.csv has bad rows:\n  " + "\n  ".join(problems))
    if no_author:
        print(f"WARNING: {len(no_author)} questions have no author ({', '.join(no_author)}).\n"
              "  The assignment requires questions written by a team member who read the\n"
              "  source; fill in the author column (or replace the question).\n")
    con.execute("DELETE FROM eval_questions")
    con.executemany("INSERT INTO eval_questions VALUES (?, ?, ?, ?, ?)", records)


def timed_searches(index, queries, k, **kwargs):
    """Run every query; return (results, queries per second, comparisons per query)."""
    index.comparisons = 0
    t0 = time.perf_counter()
    results = [index.search(q, k, **kwargs) for q in queries]
    seconds = time.perf_counter() - t0
    return results, len(queries) / seconds, index.comparisons / len(queries)


def write_report(path: str, model: str, config: str, k: int, n_queries: int,
                 embed_ms: float, builds: list[tuple], rows: list[tuple], brute_qps: float) -> None:
    chosen = next(
        (r for r in rows if r[1] == DEFAULT_PROBE),
        next((r for r in rows if r[1] is not None), rows[0]),
    )
    lines = [
        "# ANN Index Benchmark: Build Time, QPS & Recall-vs-Speed",
        "",
        f"- Model: `{model}`, chunk config: `{config}`, top-`k`: `{k}`",
        f"- Queries: {n_queries} (query embedding {embed_ms:.0f} ms each, excluded from index QPS)",
        f"- Chosen ANN probe setting: `DEFAULT_PROBE = {DEFAULT_PROBE}`",
        "",
        "## 1. Index Build Time",
        "",
        "| IVF list count (`L`) | build time (s) |",
        "|---:|---:|",
    ]
    for n_lists, build_s in builds:
        lines.append(f"| {n_lists} | {build_s:.2f}s |")

    lines += [
        "",
        "## 2. Queries Per Second (QPS) & Recall-vs-Speed Tradeoff",
        "",
        "| index | probe | recall@" + str(k) + " | QPS | speedup vs brute | dots/query |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, probe, recall, qps, cmp in rows:
        probe_str = "-" if probe is None else str(probe)
        lines.append(
            f"| {name} | {probe_str} | {recall:.2f} | {qps:.1f} | {qps / brute_qps:.1f}x | {cmp:.0f} |"
        )

    if chosen[1] is not None:
        lines += [
            "",
            "## 3. Summary of Chosen ANN Setting",
            "",
            f"- **Chosen setting:** `{chosen[0]}` at `probe={chosen[1]}` achieves **{chosen[2]:.2f} recall@{k}** "
            f"of exact brute-force results at **{chosen[3]:.1f} QPS** (**{chosen[3] / brute_qps:.1f}x** faster than brute force, "
            f"reducing comparisons from {rows[0][4]:.0f} to {chosen[4]:.0f} dot products/query).",
            "",
        ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="minilm")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--build", type=int, nargs="*", default=[],
                   help="IVF list counts to build before measuring")
    p.add_argument("--questions", default=QUESTIONS_CSV)
    p.add_argument("--out", default=os.path.join(HERE, "performance_report.md"))
    args = p.parse_args()

    con = connect()
    model = resolve_model(args.model)
    for n_lists in args.build:
        _, _, seconds = build_ivf(con, model, args.config, n_lists)
        print(f"built L={n_lists} in {seconds:.1f}s")

    load_questions(con, args.questions)
    questions = [q for (q,) in con.execute("SELECT question FROM eval_questions").fetchall()]
    t0 = time.perf_counter()
    queries = make_embedder(model).encode(questions)
    embed_ms = (time.perf_counter() - t0) * 1000 / len(queries)

    run_id = f"{datetime.datetime.now().isoformat(timespec='seconds')} {model} {args.config}"
    brute, _ = load_brute(con, model, args.config)
    exact, brute_qps, brute_cmp = timed_searches(brute, queries, args.k)
    rows = [("brute", None, 1.0, brute_qps, brute_cmp)]

    builds = con.execute("""SELECT n_lists, build_seconds FROM index_builds
                            WHERE model = ? AND config = ? ORDER BY n_lists""",
                         [model, args.config]).fetchall()
    if not builds:
        raise SystemExit(
            f"No saved IVF builds found in index_builds for model={model}, config={args.config}. "
            "Re-run with --build 32 64 216 (or your target list counts)."
        )

    for n_lists, build_s in builds:
        ivf, _ = load_ivf(con, model, args.config, n_lists)
        name = f"IVF L={n_lists} (built in {build_s:.0f}s)"
        for probe in PROBES:
            if probe > n_lists:
                continue
            approx, qps, cmp = timed_searches(ivf, queries, args.k, probe=probe)
            recall = sum(recall_at_k(a, e, args.k) for a, e in zip(approx, exact)) / len(queries)
            rows.append((name, probe, recall, qps, cmp))

    print(f"\n{len(queries)} queries, k={args.k}, {model}, {args.config}; "
          f"query embedding {embed_ms:.0f} ms each (not included below)\n")
    print(f"   {'index':<28}{'probe':>6}{'recall@' + str(args.k):>11}{'QPS':>9}"
          f"{'speedup':>9}{'dots/query':>12}")
    for name, probe, recall, qps, cmp in rows:
        print(f"   {name:<28}{probe or '-':>6}{recall:>11.2f}{qps:>9.1f}"
              f"{qps / brute_qps:>8.1f}x{cmp:>12.0f}")
        con.execute("INSERT INTO bench_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [run_id, name.split(" (")[0], probe or 0, args.k, len(queries),
                     recall, qps, cmp])

    write_report(args.out, model, args.config, args.k, len(queries), embed_ms, builds, rows, brute_qps)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
