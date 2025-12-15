import argparse
import logging
from src.services.retrieval_pipeline import RAGEngine

def main():
    # Quiet the logs for the CLI app output
    logging.getLogger().setLevel(logging.ERROR)
    
    parser = argparse.ArgumentParser(description="Deep Insight Podcaster CLI")
    parser.add_argument("query", type=str, help="The question you want to ask")
    args = parser.parse_args()

    print("\nInitializing Engine... (This may take a moment)")
    try:
        engine = RAGEngine()
        results = engine.search(args.query, top_k=3)
    except Exception as e:
        print(f"Critical Error: {e}")
        return

    print("\n" + "="*60)
    print(f"QUERY: {args.query}")
    print("="*60 + "\n")
    
    if not results:
        print("No relevant results found.")
        return

    for i, res in enumerate(results):
        print(f"RANK {i+1} | Score: {res['score']:.4f}")
        print(f"Source: {res['source_guest']} - {res['source_title']}")
        print(f"Context (Generated): {res['context']}")
        print("-" * 30)
        print(f"Content:\n{res['original_text']}")
        print("\n" + "*"*60 + "\n")

if __name__ == "__main__":
    main()