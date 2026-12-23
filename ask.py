"""Ask questions from the terminal and see which claims are supported.

Usage:
    python ask.py "How many paid leave days do I get?"
    python ask.py --offline "How many paid leave days do I get?"   # no LLM server needed
    python ask.py            # interactive mode
"""

import argparse
import sys

from hallcheck.pipeline import RAGPipeline
from hallcheck.verifier import CONTRADICTED, SKIPPED, SUPPORTED, UNSUPPORTED

ICONS = {SUPPORTED: "OK  ", CONTRADICTED: "XX  ", UNSUPPORTED: "??  ", SKIPPED: "--  "}


def show(result: dict) -> None:
    check = result["check"]
    print(f"\nAnswer ({result['engine']}):\n{result['answer']}\n")
    if result["retrieval"]["low_confidence"]:
        print(f"Warning: low retrieval confidence (top match {result['retrieval']['top_score']:.2f} "
              f"< {result['retrieval']['min_score']:.2f}). The documents may not cover this question.\n")
    print("Claim check  (OK = supported, XX = contradicted, ?? = not in sources, -- = skipped)")
    for c in check.claims:
        print(f"  {ICONS[c.verdict]}{c.claim}")
        if c.verdict in (CONTRADICTED, UNSUPPORTED):
            print(f"        reason: {c.reason}")
            if c.evidence:
                print(f"        closest evidence ({c.evidence_source}): {c.evidence[:160]}")
    t = result["timing_ms"]
    verdict = "POSSIBLE HALLUCINATION" if check.hallucinated else "All claims supported"
    print(f"\n{verdict} | risk {check.risk_score:.2f} | retrieval {t['retrieval']:.0f} ms, "
          f"generation {t['generation']:.0f} ms, checking {t['checking']:.0f} ms\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="question to ask (omit for interactive mode)")
    parser.add_argument("--offline", action="store_true", help="use the offline extractive answerer (no LLM server)")
    args = parser.parse_args()

    print("Loading models (the first run downloads them, which can take a few minutes)...")
    generator = None
    if args.offline:
        from hallcheck.generator import ExtractiveGenerator

        generator = ExtractiveGenerator()
    try:
        pipeline = RAGPipeline(generator=generator)
    except Exception as e:
        print(f"Could not start the pipeline: {e}")
        sys.exit(1)
    if args.question:
        show(pipeline.ask(" ".join(args.question)))
        return
    while True:
        try:
            question = input("Question (empty to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        try:
            show(pipeline.ask(question))
        except Exception as e:
            print(f"Request failed. Is your LLM running and set in .env (or try --offline)? Details: {e}\n")


if __name__ == "__main__":
    main()
