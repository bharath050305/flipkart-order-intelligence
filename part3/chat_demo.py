"""
Quick single-question CLI demo of the MOCK_LLM agent.

Usage:
    python part3/chat_demo.py "How many days do I have to return apparel?"
    python part3/chat_demo.py --thread demo1 "Check return risk for order ORD-9 [...]"
"""
import argparse
import json

from agent import run_turn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--thread", default="cli-session")
    args = parser.parse_args()

    result = run_turn(args.message, thread_id=args.thread)
    print(json.dumps(result["final_answer"], indent=2))


if __name__ == "__main__":
    main()
