"""
Command-line entry point.

    python main.py ingest [--reset]
    python main.py ask "Can I cancel my order after it's been prepared?"
"""

import argparse

from src.rag import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG support assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Load, chunk, embed and store documents")
    ingest.add_argument("--reset", action="store_true", help="Drop the collection before ingesting")

    ask = sub.add_parser("ask", help="Answer a question from the documents")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=None)

    args = parser.parse_args()
    pipeline = RAGPipeline()

    if args.command == "ingest":
        pipeline.ingest(reset=args.reset)
    else:
        result = pipeline.ask(args.question, top_k=args.top_k)
        print(f"\n{result.answer}\n\nSources:")
        for i, chunk in enumerate(result.sources, start=1):
            print(f"  [{i}] {chunk.citation}  score={chunk.score:.3f}")


if __name__ == "__main__":
    main()
