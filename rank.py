import argparse
import gzip
import json
import os
import sys
from datetime import datetime
from tqdm import tqdm

# List of service/consulting companies (candidates with *only* these in career are excluded)
SERVICE_COMPANIES = {
    "Infosys", "Wipro", "TCS", "Capgemini", "HCL", "Accenture", "Cognizant", "Tech Mahindra", "Mphasis"
}

# 12 non-technical/irrelevant roles to filter out early
IRRELEVANT_TITLES = {
    "Business Analyst", "HR Manager", "Mechanical Engineer", "Accountant", "Project Manager",
    "Customer Support", "Operations Manager", "Content Writer", "Sales Executive", "Civil Engineer",
    "Graphic Designer", "Marketing Manager"
}

# Dict of founding years for new startups
COMPANY_FOUNDING_YEARS = {
    "Krutrim": 2023,
    "Sarvam AI": 2023,
    "CRED": 2018,
    "Rephrase.ai": 2019,
    "Glance": 2019,
}

def is_honeypot(candidate, current_date=datetime(2026, 6, 17)):
    """
    Detect impossible synthetic candidate profiles (Honeypots).
    """
    # Heuristic 1: Skill duration anomaly
    for skill in candidate.get("skills", []):
        prof = skill.get("proficiency")
        dur = skill.get("duration_months", 0)
        if prof in ["expert", "advanced"] and dur == 0:
            return True, "skill_duration_anomaly"

    total_duration_months = 0
    for job in candidate.get("career_history", []):
        company = job.get("company", "")
        start_date_str = job.get("start_date")
        end_date_str = job.get("end_date")
        duration = job.get("duration_months", 0)
        total_duration_months += duration

        # Heuristic 2: Startup founding anomaly (working at startup before it existed)
        if company in COMPANY_FOUNDING_YEARS and start_date_str:
            try:
                start_year = int(start_date_str.split("-")[0])
                founding_year = COMPANY_FOUNDING_YEARS[company]
                if start_year < founding_year:
                    return True, "startup_founding_anomaly"
            except ValueError:
                pass

        # Heuristic 3: Startup duration anomaly (duration longer than startup's age since 2023)
        if company in ["Krutrim", "Sarvam AI"] and duration > 36:
            return True, "startup_duration_anomaly"

        # Heuristic 4: Date consistency check
        if start_date_str:
            try:
                start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
                if end_date_str:
                    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
                    elapsed = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
                    if abs(elapsed - duration) > 3:
                        return True, "date_duration_mismatch"
                else:
                    elapsed = (current_date.year - start_date.year) * 12 + (current_date.month - start_date.month)
                    if duration - elapsed > 3:
                        return True, "impossible_current_duration"
            except ValueError:
                pass

    # Heuristic 5: Total stated experience mismatch vs history durations
    years_exp = candidate["profile"].get("years_of_experience", 0)
    history_years = total_duration_months / 12.0
    if abs(years_exp - history_years) > 3.0:
        return True, "experience_mismatch"

    return False, ""

def process_candidates(candidates_path):
    print(f"Opening candidate stream from: {candidates_path}")
    
    is_gzip = candidates_path.endswith(".gz")
    open_fn = gzip.open if is_gzip else open
    mode = "rt" if is_gzip else "r"
    
    total_count = 0
    title_dropped = 0
    exp_dropped = 0
    service_dropped = 0
    honeypot_dropped = 0
    survived_count = 0
    
    honeypot_reasons = {}
    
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
                
            # 4. Honeypot Filter
            flagged, reason = is_honeypot(candidate)
            if flagged:
                honeypot_dropped += 1
                honeypot_reasons[reason] = honeypot_reasons.get(reason, 0) + 1
                continue
                
            # Survival
            survived_count += 1
            
    print("\n" + "="*50)
    print(" PIPELINE EXECUTION SUMMARY")
    print("="*50)
    print(f"Total starting candidates:     {total_count}")
    print(f"Dropped by Title filter:       {title_dropped}")
    print(f"Dropped by Experience filter:  {exp_dropped}")
    print(f"Dropped by Service-only rule:  {service_dropped}")
    print(f"Dropped by Honeypot filter:    {honeypot_dropped}")
    print(f"Final candidates survived:     {survived_count}")
    print("="*50)
    print(" Honeypot breakdown:")
    for reason, count in honeypot_reasons.items():
        print(f"  - {reason:<30}: {count}")
    print("="*50)

def main():
    parser = argparse.ArgumentParser(description="Offline Candidate Discovery with Honeypot Filter")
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
