import argparse
import gzip
import json
import os
import sys
from datetime import datetime
from tqdm import tqdm

def process_candidates(candidates_path):
    print(f"Opening candidate stream from: {candidates_path}")
    
    is_gzip = candidates_path.endswith(".gz")
    open_fn = gzip.open if is_gzip else open
    mode = "rt" if is_gzip else "r"
    
    total_count = 0
    with open_fn(candidates_path, mode, encoding="utf-8") as f:
        for line in tqdm(f, desc="Streaming Candidates", total=100000, unit="lines"):
            if not line.strip():
                continue
            total_count += 1
            candidate = json.loads(line)
            
    print(f"Total candidates streamed: {total_count}")

def main():
    parser = argparse.ArgumentParser(description="Offline Candidate Discovery Baseline")
    parser.add_argument(
        "--candidates",
        type=str,
        default="./India_runs_data_and_ai_challenge/candidates.jsonl",
        help="Path to candidates.jsonl or candidates.jsonl.gz"
    )
    args = parser.parse_args()
    
    if not os.path.exists(args.candidates):
        gz_fallback = args.candidates + ".gz"
        if os.path.exists(gz_fallback):
            args.candidates = gz_fallback
        else:
            print(f"Error: Candidates file not found at {args.candidates}")
            sys.exit(1)
            
    start_time = datetime.now()
    process_candidates(args.candidates)
    end_time = datetime.now()
    print(f"Ingestion completed in: {end_time - start_time}")

if __name__ == "__main__":
    main()
