"""Final evaluation: labeled questions, passage retrieval, and answer quality.

    python3 evaluate-v3.py                 # IVF vs brute force, bm25, hybrid, plus LLM answers
    python3 evaluate-v3.py --no-llm        # retrieval scores only

Writes evaluation_report.md next to this file.

Retrieval (same idea as evaluate.py, but the hit is the passage, not only
the document):

    recall@k    share of questions whose gold passage is in the top k chunks
    MRR@10      1 / rank of the first chunk that matches that passage

Answer quality uses the same prompt as milestone.py / ask.py, then a 3-point
rubric on every answer. An LLM judge re-grades spot-check questions
(SCORE 0-2). The configurations compare IVF, brute force, BM25, and hybrid
retrieval (top 3 chunks in the prompt). The report also breaks down retrieval
and answer quality between "own" and "partner" question sets.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time

from db import connect
from rag import (DEFAULT_CONFIG, DEFAULT_PROBE, LLM_MODEL, build_prompt, call_llm,
                 fetch_chunks, llm_configured, make_retriever)

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_CSV = os.path.join(HERE, "eval_questions.csv")
DEPTH = 10
RECALL_KS = (1, 3, 5, 10)


def first_rank(flags: list[bool]) -> int | None:
    return next((rank for rank, ok in enumerate(flags, start=1) if ok), None)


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


SPOT_CHECKS = {"ed-01", "ed-06", "ed-11", "ed-16", "ed-21", "ed-26"}

# name, retriever kind, chunks passed to the LLM, IVF probe (ignored by brute/bm25)
CONFIGS = [
    ("ivf-k3", "ivf", 3, DEFAULT_PROBE),
    ("brute-k3", "brute", 3, DEFAULT_PROBE),
    ("bm25-k3", "bm25", 3, None),
    ("hybrid-k3", "hybrid", 3, DEFAULT_PROBE),
]


def open_db():
    """Use the DuckDB file that already holds the college corpus."""
    candidates = []
    if os.environ.get("RAG_DB"):
        candidates.append(os.environ["RAG_DB"])
    candidates += [
        os.path.join(HERE, "colleges.duckdb"),
    ]
    seen = set()
    for path in candidates:
        if not path or path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        con = connect(path)
        n = con.execute("SELECT count(*) FROM documents").fetchone()[0]
        if n:
            print(f"database: {path} ({n} documents)")
            return con
        con.close()
    raise SystemExit("No colleges.duckdb with documents found. Set RAG_DB.")


def passage_hit(chunk: dict, doc_ids: list[str], pattern: str | None) -> bool:
    if chunk["doc_id"] not in doc_ids or not pattern:
        return False
    return re.search(re.escape(pattern), chunk["text"], re.I) is not None


def score_retrieval(con, retriever, questions: list[tuple], k_search: int = DEPTH) -> list[dict]:
    rows = []
    for q_id, question, doc_ids, author, pattern in questions:
        t0 = time.perf_counter()
        hits = retriever.search(question, k_search)
        seconds = time.perf_counter() - t0
        ids = [cid for _, cid in hits]
        chunks = fetch_chunks(con, ids)
        ordered = [chunks[cid] for cid in ids if cid in chunks]
        doc_rank = first_rank([c["doc_id"] in doc_ids for c in ordered])
        passage_rank = first_rank([passage_hit(c, doc_ids, pattern) for c in ordered])
        rows.append({
            "q_id": q_id,
            "question": question,
            "doc_ids": doc_ids,
            "author": author.strip(),
            "pattern": pattern,
            "doc_rank": doc_rank,
            "passage_rank": passage_rank,
            "seconds": seconds,
            "top": ordered[0]["heading"] if ordered else "(nothing)",
        })
    return rows


def mean_reciprocal(ranks: list[int | None]) -> float:
    return sum((1 / r) if r else 0.0 for r in ranks) / len(ranks) if ranks else 0.0


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r and r <= k) / len(ranks) if ranks else 0.0


def retrieval_summary(rows: list[dict]) -> dict:
    passage = [r["passage_rank"] for r in rows]
    docs = [r["doc_rank"] for r in rows]
    out = {
        "n": len(rows),
        "passage_mrr": mean_reciprocal(passage),
        "doc_mrr": mean_reciprocal(docs),
        "seconds": (sum(r["seconds"] for r in rows) / len(rows)) if rows else 0.0,
    }
    for k in RECALL_KS:
        out[f"p@{k}"] = recall_at(passage, k)
        out[f"d@{k}"] = recall_at(docs, k)
    return out


def rubric(answer: str, pattern: str | None, chunks: list[dict]) -> tuple[int, str]:
    """3-point rubric: gold fact, a real citation, and supported-or-abstained."""
    if not answer or answer.startswith("[no answer"):
        return 0, "no answer"
    fact = bool(pattern and re.search(re.escape(pattern), answer, re.I) is not None)
    cited = bool(re.findall(r"\[wp:[^\]]+\]", answer))
    supported = bool(pattern and any(re.search(re.escape(pattern), c["text"], re.I) for c in chunks))
    abstain = re.search(r"do not contain|does not contain|not contain the answer|cannot find|don't know",
                        answer, re.I) is not None
    support_point = (supported and fact) or ((not supported) and abstain and not fact)
    notes = []
    notes.append("fact" if fact else "missed fact")
    notes.append("cited" if cited else "no citation")
    notes.append("supported" if support_point else "unsupported")
    return int(fact) + int(cited) + int(support_point), ", ".join(notes)


def judge(question: str, pattern: str | None, chunks: list[dict], answer: str) -> tuple[int | None, str]:
    """LLM judge for a spot check. Returns (0-2 or None, one-line reason)."""
    sources = []
    for c in chunks:
        body = c["text"].split("\n", 1)[-1].replace("\n", " ")
        sources.append(f"[{c['chunk_id']}] {c['heading']}: {body[:500]}")
    gold_line = (
        f"Gold fact (a phrase the true passage contains): {pattern}\n"
        if pattern else "Gold fact: not specified; grade strictly on whether the sources support the answer.\n"
    )
    prompt = (
        "Grade this RAG answer against the gold fact. Use only the sources.\n"
        f"{gold_line}"
        f"Question: {question}\n\n"
        "Sources:\n" + "\n".join(sources) + "\n\n"
        f"Answer:\n{answer}\n\n"
        "Score 2 if the answer states the gold fact (or directly answers the question) and the sources support it, "
        "1 if it is only partly right, 0 if it misses or contradicts the gold fact or is unsupported.\n"
        "Reply in exactly two lines:\nSCORE: <0, 1, or 2>\nREASON: <one sentence>"
    )
    try:
        reply = call_llm(prompt)
    except SystemExit as e:
        return None, str(e)[:200]
    score = re.search(r"SCORE:\s*([012])", reply or "")
    reason = re.search(r"REASON:\s*(.+)", reply or "")
    if not score:
        return None, (reply or "judge returned nothing")[:200]
    return int(score.group(1)), (reason.group(1).strip() if reason else reply.strip()[:200])


def answer_one(retriever, question: str, k: int) -> tuple[str | None, list[dict]]:
    chunks = retriever.retrieve(question, k)
    if not llm_configured():
        return None, chunks
    try:
        reply = call_llm(build_prompt(question, chunks))
    except SystemExit as e:
        return f"[no answer: {e}]", chunks
    return reply, chunks


def fmt(x: float) -> str:
    return f"{x:.2f}"


def fmt_delta(own_val: float, partner_val: float) -> str:
    diff = own_val - partner_val
    return f"{diff:+.2f}"


def winner_text(summaries: list[dict], answer_means: dict[str, float | None]) -> str:
    """Pick a winner from passage MRR, then the answer rubric, then speed."""
    ranked = sorted(summaries, key=lambda s: (
        round(s["passage_mrr"], 2),
        answer_means.get(s["name"]) or -1,
        -s["seconds"],
    ), reverse=True)
    best, other = ranked[0], ranked[1]
    reasons = []
    if round(best["passage_mrr"], 2) > round(other["passage_mrr"], 2):
        reasons.append(
            f"passage MRR@10 is {fmt(best['passage_mrr'])} vs runner-up {other['name']} ({fmt(other['passage_mrr'])}) "
            f"(recall@3 {fmt(best['p@3'])} vs {fmt(other['p@3'])})"
        )
    else:
        reasons.append(
            f"passage MRR@10 is tied at {fmt(best['passage_mrr'])} with {other['name']} "
            f"(recall@3 {fmt(best['p@3'])} vs {fmt(other['p@3'])})"
        )
    ba, oa = answer_means.get(best["name"]), answer_means.get(other["name"])
    if ba is not None and oa is not None and abs(ba - oa) >= 0.05:
        reasons.append(f"mean answer rubric {ba:.2f}/3 vs {oa:.2f}/3")
    elif ba is not None and oa is not None:
        reasons.append(f"mean answer rubric is essentially tied ({ba:.2f}/3 vs {oa:.2f}/3)")
    reasons.append(f"mean retrieval time {best['seconds'] * 1000:.0f} ms vs {other['seconds'] * 1000:.0f} ms")
    if best["name"].startswith("ivf"):
        why = (
            "IVF matched or beat the other retrievers on the gold passages while searching only "
            f"{DEFAULT_PROBE} cluster lists instead of every chunk."
        )
    elif best["name"].startswith("brute"):
        why = (
            "Brute force scores every chunk, keeping passages that IVF's probed lists or keyword search missed. "
            "Exact vector search is the better configuration on this question set."
        )
    elif best["name"].startswith("bm25"):
        why = (
            "BM25 exact keyword matching outperformed dense vector retrieval on the exact terms "
            "and phrasing in this question set."
        )
    elif best["name"].startswith("hybrid"):
        why = (
            "Hybrid rank fusion combined BM25 lexical matching with IVF semantic search, "
            "capturing gold passages that either method missed alone."
        )
    else:
        why = "It achieved the strongest overall balance of passage MRR, answer quality, and latency."
    return f"**{best['name']}** won. {'; '.join(reasons)}. {why}"


def team_comparison_lines(summaries: list[dict], rows_by: dict, answers_by: dict, use_llm: bool) -> list[str]:
    """Build a Markdown section comparing 'own' vs 'partner' questions across metrics."""
    lines = ["", "## Own vs. Partner Question Comparison", ""]
    all_rows = rows_by[summaries[0]["name"]]
    own_count = sum(1 for r in all_rows if r["author"] == "own")
    partner_count = sum(1 for r in all_rows if r["author"] == "partner")

    if own_count == 0 or partner_count == 0:
        lines.append(
            f"Only `{'own' if own_count else 'partner'}` questions were present in this run "
            f"(own={own_count}, partner={partner_count}); include both in `eval_questions.csv` "
            "to view a side-by-side comparison."
        )
        return lines

    lines += [
        f"Compares retrieval and answer performance on `own` questions (`n={own_count}`) versus "
        f"`partner` questions (`n={partner_count}`) across each retriever configuration.",
        "",
        "| config | author | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | mean rubric (0-3) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    best_name = sorted(summaries, key=lambda s: round(s["passage_mrr"], 2), reverse=True)[0]["name"]
    best_own_sum: dict | None = None
    best_partner_sum: dict | None = None

    for s in summaries:
        name = s["name"]
        rows = rows_by[name]
        ans_lookup = {a["q_id"]: a["rubric"] for a in answers_by.get(name, [])}
        group_summaries: dict[str, dict] = {}
        group_rubrics: dict[str, float | None] = {}

        for grp in ("own", "partner"):
            grp_rows = [r for r in rows if r["author"] == grp]
            gs = retrieval_summary(grp_rows)
            group_summaries[grp] = gs
            if use_llm and grp_rows:
                grp_scores = [ans_lookup[r["q_id"]] for r in grp_rows if r["q_id"] in ans_lookup]
                group_rubrics[grp] = (sum(grp_scores) / len(grp_scores)) if grp_scores else None
                rubric_str = f"{group_rubrics[grp]:.2f}" if group_rubrics[grp] is not None else "n/a"
            else:
                group_rubrics[grp] = None
                rubric_str = "n/a"

            lines.append(
                f"| {name} | {grp} | {gs['n']} | {fmt(gs['p@1'])} | {fmt(gs['p@3'])} | {fmt(gs['p@5'])} | "
                f"{fmt(gs['p@10'])} | {fmt(gs['passage_mrr'])} | {fmt(gs['doc_mrr'])} | {rubric_str} |"
            )

        own_s, part_s = group_summaries["own"], group_summaries["partner"]
        if use_llm and group_rubrics["own"] is not None and group_rubrics["partner"] is not None:
            rubric_delta = fmt_delta(group_rubrics["own"], group_rubrics["partner"])
        else:
            rubric_delta = "n/a"
        lines.append(
            f"| {name} | **diff (own - partner)** | - | {fmt_delta(own_s['p@1'], part_s['p@1'])} | "
            f"{fmt_delta(own_s['p@3'], part_s['p@3'])} | {fmt_delta(own_s['p@5'], part_s['p@5'])} | "
            f"{fmt_delta(own_s['p@10'], part_s['p@10'])} | {fmt_delta(own_s['passage_mrr'], part_s['passage_mrr'])} | "
            f"{fmt_delta(own_s['doc_mrr'], part_s['doc_mrr'])} | {rubric_delta} |"
        )
        if name == best_name:
            best_own_sum, best_partner_sum = own_s, part_s

    if best_own_sum and best_partner_sum:
        mrr_gap = best_own_sum["passage_mrr"] - best_partner_sum["passage_mrr"]
        if abs(mrr_gap) < 0.05:
            takeaway = (
                f"On `{best_name}`, passage MRR@10 is balanced between `own` ({fmt(best_own_sum['passage_mrr'])}) "
                f"and `partner` ({fmt(best_partner_sum['passage_mrr'])}) questions, showing consistent generalization "
                "to unseen partner-written queries."
            )
        elif mrr_gap > 0:
            takeaway = (
                f"On `{best_name}`, `own` questions achieved higher passage MRR@10 ({fmt(best_own_sum['passage_mrr'])}) "
                f"than `partner` questions ({fmt(best_partner_sum['passage_mrr'])}, diff {mrr_gap:+.2f}), "
                "indicating slight overfitting to phrasing or chunk patterns familiar to our own team."
            )
        else:
            takeaway = (
                f"On `{best_name}`, `partner` questions achieved higher passage MRR@10 ({fmt(best_partner_sum['passage_mrr'])}) "
                f"than `own` questions ({fmt(best_own_sum['passage_mrr'])}, diff {mrr_gap:+.2f}), "
                "showing strong retrieval generalization on externally authored queries."
            )
        lines += ["", takeaway]

    return lines


def write_report(path: str, db_note: str, questions: list[tuple], summaries: list[dict],
                 rows_by: dict, answers_by: dict, judges_by: dict, use_llm: bool) -> None:
    authors = ", ".join(sorted({q[3] for q in questions if q[3]})) or "unknown"
    config_desc = ", ".join(
        f"`{name}` ({kind}" + (f", probe {probe}" if kind in ("ivf", "hybrid") else "") + f", k={k})"
        for name, kind, k, probe in CONFIGS
    )
    lines = [
        "# Evaluation",
        "",
        f"- Questions: {len(questions)} (author: {authors}), each with a source doc id and a gold passage pattern",
        f"- Corpus: {db_note}",
        f"- Answer model: {LLM_MODEL if use_llm else 'not called'}",
        f"- Configurations: {config_desc}, chunk config `{DEFAULT_CONFIG}`",
        "",
        "## Retrieval",
        "",
        "Passage metrics require the chunk to come from the labeled document and to contain the gold pattern. "
        "Document metrics only require the right article.",
        "",
        "| config | n | P@1 | P@3 | P@5 | P@10 | passage MRR | doc MRR | ms/query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['name']} | {s['n']} | {fmt(s['p@1'])} | {fmt(s['p@3'])} | {fmt(s['p@5'])} | "
            f"{fmt(s['p@10'])} | {fmt(s['passage_mrr'])} | {fmt(s['doc_mrr'])} | {s['seconds'] * 1000:.0f} |"
        )
    misses = [r for r in rows_by[summaries[0]["name"]] if not r["passage_rank"] or r["passage_rank"] > 3]
    lines += ["", f"Passage misses in the top 3 for `{summaries[0]['name']}`: {len(misses)}.", ""]
    for r in misses:
        lines.append(f"- {r['q_id']} [{r['author']}] passage rank {r['passage_rank'] or '-'} ({r['pattern']}): {r['question']}")

    lines += team_comparison_lines(summaries, rows_by, answers_by, use_llm)

    answer_means: dict[str, float | None] = {}
    lines += ["", "## Answer quality", ""]
    if not use_llm:
        lines.append("No answers were generated (`--no-llm` or no API key). The rubric and judge were skipped.")
        for s in summaries:
            answer_means[s["name"]] = None
    else:
        lines += [
            "Rubric, 1 point each: the answer contains the gold pattern, it cites a chunk id, "
            "and it is supported by the retrieved chunks (or it abstains when the pattern is absent).",
            "",
            "| config | mean rubric (0-3) | spot-check judge (0-2) |",
            "|---|---:|---:|",
        ]
        for s in summaries:
            name = s["name"]
            scores = [a["rubric"] for a in answers_by[name]]
            answer_means[name] = sum(scores) / len(scores)
            judged = [j["score"] for j in judges_by[name] if j["score"] is not None]
            judge_mean = f"{sum(judged) / len(judged):.2f}" if judged else "n/a"
            lines.append(f"| {name} | {answer_means[name]:.2f} | {judge_mean} |")
        lines += ["", "### Spot checks", ""]
        for name in answers_by:
            lines.append(f"#### {name}")
            lines.append("")
            for j in judges_by[name]:
                score = "-" if j["score"] is None else str(j["score"])
                lines.append(f"- **{j['q_id']}** judge {score}/2. {j['reason']}")
                lines.append(f"  - Q: {j['question']}")
                snippet = (j["answer"] or "").replace("\n", " ")
                if len(snippet) > 280:
                    snippet = snippet[:280] + "…"
                lines.append(f"  - A: {snippet}")
            lines.append("")

    lines += ["## Which won", "", winner_text(summaries, answer_means), ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="minilm")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--questions", default=QUESTIONS_CSV)
    p.add_argument("--team", choices=["own", "partner", "all"], default="all")
    p.add_argument("--no-llm", action="store_true", help="retrieval scores only")
    p.add_argument("--out", default=os.path.join(HERE, "evaluation_report.md"))
    args = p.parse_args()

    con = open_db()
    load_questions(con, args.questions)
    where = "" if args.team == "all" else f"WHERE author = '{args.team}'"
    questions = con.execute(f"""
        SELECT q_id, question, relevant_doc_ids, author, answer_pattern
        FROM eval_questions {where}
        ORDER BY q_id
    """).fetchall()

    spot_checks = {q[0] for q in questions} & SPOT_CHECKS
    if not spot_checks:
        spot_checks = {q[0] for q in questions[::5][:6]}

    n_docs, n_chunks = con.execute(
        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks WHERE config = ?)",
        [args.config]).fetchone()
    db_note = f"{n_docs} documents, {n_chunks} `{args.config}` chunks"
    use_llm = not args.no_llm and llm_configured()
    if not args.no_llm and not use_llm:
        print("No LLM API key configured (see rag.py): retrieval scores only.")

    summaries, rows_by, answers_by, judges_by = [], {}, {}, {}
    for name, kind, k, probe in CONFIGS:
        print(f"\n== {name} ==")
        t0 = time.time()
        retriever = make_retriever(con, kind, args.model, args.config, probe)
        print(f"loaded in {time.time() - t0:.1f}s")
        rows = score_retrieval(con, retriever, questions)
        summary = retrieval_summary(rows)
        summary["name"] = name
        summaries.append(summary)
        rows_by[name] = rows
        print(f"  passage R@3 {summary['p@3']:.2f}  MRR {summary['passage_mrr']:.2f}  "
              f"doc MRR {summary['doc_mrr']:.2f}")
        answers_by[name], judges_by[name] = [], []
        if not use_llm:
            continue
        for row in rows:
            answer, chunks = answer_one(retriever, row["question"], k)
            score, note = rubric(answer or "", row["pattern"], chunks[:k])
            answers_by[name].append({"q_id": row["q_id"], "rubric": score, "note": note, "answer": answer})
            print(f"  {row['q_id']} rubric {score}/3  {note}")
            if row["q_id"] in spot_checks:
                j_score, reason = judge(row["question"], row["pattern"], chunks[:k], answer or "")
                judges_by[name].append({
                    "q_id": row["q_id"], "question": row["question"],
                    "score": j_score, "reason": reason, "answer": answer,
                })
                print(f"    judge {j_score}: {reason[:120]}")

    write_report(args.out, db_note, questions, summaries, rows_by, answers_by, judges_by, use_llm)
    print("\n" + winner_text(summaries, {
        s["name"]: (sum(a["rubric"] for a in answers_by[s["name"]]) / len(answers_by[s["name"]])
                    if answers_by[s["name"]] else None)
        for s in summaries
    }))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()