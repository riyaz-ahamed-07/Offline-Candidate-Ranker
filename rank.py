import argparse
import gzip
import json
import os
import sys
from datetime import datetime
from tqdm import tqdm

# List of service/consulting companies
SERVICE_COMPANIES = {
    "Infosys", "Wipro", "TCS", "Capgemini", "HCL", "Accenture", "Cognizant", "Tech Mahindra", "Mphasis"
}

# 12 non-technical/irrelevant roles to filter out early
IRRELEVANT_TITLES = {
    "Business Analyst", "HR Manager", "Mechanical Engineer", "Accountant", "Project Manager",
    "Customer Support", "Operations Manager", "Content Writer", "Sales Executive", "Civil Engineer",
    "Graphic Designer", "Marketing Manager"
}

def process_candidates(candidates_path):
    print(f"Opening candidate stream from: {candidates_path}")
    
    is_gzip = candidates_path.endswith(".gz")
    open_fn = gzip.open if is_gzip else open
    mode = "rt" if is_gzip else "r"
    
    total_count = 0
    title_dropped = 0
    exp_dropped = 0
    service_dropped = 0
    survived_count = 0
    
    with open_fn(candidates_path, mode, encoding="utf-8") as f:
        for line in tqdm(f, desc="Ingesting & Filtering", total=100000, unit="lines"):
            if not line.strip():
                continue
            
            total_count += 1
            candidate = json.loads(line)
            
            # 1. Title Filter
            current_title = candidate["profile"].get("current_title", "")
            if current_title in IRRELEVANT_TITLES:
                title_dropped += 1
                continue
                
            # 2. Experience Filter
            years_exp = candidate["profile"].get("years_of_experience", 0)
            if not (4.0 <= years_exp <= 15.0):
                exp_dropped += 1
                continue
                
            # 3. Service Company Filter
            history = candidate.get("career_history", [])
            companies = [job.get("company") for job in history if job.get("company")]
            if companies and all(c in SERVICE_COMPANIES for c in companies):
                service_dropped += 1
                continue
                
            # Survival
            survived_count += 1
            
    print("\n" + "="*50)
    print(" PIPELINE FILTERING SUMMARY")
    print("="*50)
    print(f"Total starting candidates:     {total_count}")
    print(f"Dropped by Title filter:       {title_dropped}")
    print(f"Dropped by Experience filter:  {exp_dropped}")
    print(f"Dropped by Service-only rule:  {service_dropped}")
    print(f"Final candidates survived:     {survived_count}")
    print("="*50)

def main():
    parser = argparse.ArgumentParser(description="Offline Candidate Discovery with Hard Filters")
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
    print(f"Ingestion and filtering completed in: {end_time - start_time}")

if __name__ == "__main__":
    main()
