import os
import argparse
import gzip
import json
import csv
import sys
from datetime import datetime
from tqdm import tqdm

# Configure environment variables to prevent virtual memory over-allocation and paging crashes on Windows
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import torch
# Run PyTorch strictly single-threaded to minimize threading overhead and RAM thrashing
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from sentence_transformers import SentenceTransformer
import torch.nn.functional as F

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

def get_behavioral_multiplier(signals, current_date=datetime(2026, 6, 17)):
    """
    Compute behavioral multiplier scoring based on platform signals.
    """
    if not signals:
        return 1.0

    # 1. Recruiter Response Rate
    response_rate = signals.get("recruiter_response_rate", 1.0)
    response_mult = 0.5 + 0.5 * response_rate

    # 2. Activity Recency
    active_date_str = signals.get("last_active_date")
    activity_mult = 1.0
    if active_date_str:
        try:
            active_date = datetime.strptime(active_date_str, "%Y-%m-%d")
            elapsed_days = (current_date - active_date).days
            if elapsed_days > 180:
                activity_mult = 0.5
            elif elapsed_days > 90:
                activity_mult = 0.8
        except ValueError:
            pass

    # 3. Open to Work Flag
    open_to_work = signals.get("open_to_work_flag", False)
    otw_mult = 1.1 if open_to_work else 0.9

    # 4. Notice Period
    notice_days = signals.get("notice_period_days", 60)
    if notice_days <= 30:
        notice_mult = 1.1
    elif notice_days > 90:
        notice_mult = 0.7
    else:
        notice_mult = 0.9

    # 5. Platform Trust (verified phone & email)
    verified = signals.get("verified_email", False) and signals.get("verified_phone", False)
    trust_mult = 1.05 if verified else 0.95

    # 6. Profile Completeness
    completeness = signals.get("profile_completeness_score", 100)
    comp_mult = 0.9 + 0.1 * (completeness / 100.0)

    return response_mult * activity_mult * otw_mult * notice_mult * trust_mult * comp_mult

def generate_reasoning(candidate, final_score):
    """
    Generate factual, personalized 1-2 sentence description explaining the fit.
    """
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "Software Engineer")
    years_exp = profile.get("years_of_experience", 0.0)

    skills = [s["name"] for s in candidate.get("skills", [])]
    ai_keywords = {"Machine Learning", "Deep Learning", "NLP", "Natural Language Processing", "Embeddings", "PyTorch", "TensorFlow", "Search", "Ranking", "Recommendation", "Vector"}
    matched_skills = [s for s in skills if any(k.lower() in s.lower() for k in ai_keywords)]

    signals = candidate.get("redrob_signals", {})
    response_rate = int(signals.get("recruiter_response_rate", 0) * 100)
    notice = signals.get("notice_period_days", 0)

    skills_phrase = f"skilled in {', '.join(matched_skills[:3])}" if matched_skills else f"skilled in {', '.join(skills[:3])}"

    reasoning = (
        f"Experienced {title} with {years_exp:.1f} years of experience, {skills_phrase}. "
        f"Strong fit with {response_rate}% recruiter response rate and a {notice}-day notice period."
    )
    return reasoning

def process_candidates(candidates_path, model_path, output_path):
    print(f"Opening candidate stream from: {candidates_path}")
    
    is_gzip = candidates_path.endswith(".gz")
    open_fn = gzip.open if is_gzip else open
    mode = "rt" if is_gzip else "r"
    
    total_count = 0
    title_dropped = 0
    exp_dropped = 0
    service_dropped = 0
    honeypot_dropped = 0
    survived_candidates = []
    candidate_texts = []
    
    # First Pass: Stream and apply hard filters + honeypot detection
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
            flagged, _ = is_honeypot(candidate)
            if flagged:
                honeypot_dropped += 1
                continue
                
            # Keep candidate and construct compact text profile for encoding
            survived_candidates.append(candidate)
            
            headline = candidate["profile"].get("headline", "")
            summary = candidate["profile"].get("summary", "")
            skills = [s["name"] for s in candidate.get("skills", [])[:5]] # Keep first 5 skills
            skills_str = ", ".join(skills)
            
            # Short representation of career history to minimize memory footprint
            jobs_list = [f"{j.get('title')} at {j.get('company')}" for j in history[:2]]
            jobs_str = ", ".join(jobs_list)
            
            text_profile = f"Title: {current_title}. Headline: {headline}. Summary: {summary[:200]}. Skills: {skills_str}. Experience: {jobs_str}."
            candidate_texts.append(text_profile)
            
    print(f"\nIngestion and pre-filtering completed.")
    print(f"Total processed: {total_count}")
    print(f"Survived filters: {len(survived_candidates)}")
    
    if not survived_candidates:
        print("No candidates survived filtering. Exiting.")
        return

    # Load SentenceTransformer model offline
    print(f"Loading SentenceTransformer model from {model_path}...")
    model = SentenceTransformer(model_path, local_files_only=True, device="cpu")
    
    # Load and encode the Job Description text
    jd_text = (
        "Senior AI Engineer, Founding Team. Production experience with embeddings-based retrieval systems "
        "(sentence-transformers, OpenAI embeddings, BGE, E5) and vector databases (Pinecone, Weaviate, Qdrant, "
        "Milvus, OpenSearch, FAISS). Strong Python and code quality. Experience designing evaluation frameworks "
        "for ranking systems (NDCG, MRR, MAP, A/B testing). Building and shipping end-to-end ranking, search, or "
        "recommendation systems at product companies. LLM fine-tuning (LoRA, QLoRA, PEFT), Learning-to-Rank (XGBoost, neural), "
        "and NLP."
    )
    jd_path = os.path.join(os.path.dirname(candidates_path), "job_description.txt")
    if os.path.exists(jd_path):
        try:
            with open(jd_path, "r", encoding="utf-8") as f:
                jd_text = f.read()
            print("Loaded Job Description from job_description.txt")
        except Exception:
            pass

    print("Encoding Job Description...")
    jd_embedding = model.encode(jd_text, convert_to_tensor=True, device="cpu")
    
    print("Encoding candidates...")
    candidate_embeddings = model.encode(candidate_texts, batch_size=32, convert_to_tensor=True, show_progress_bar=True, device="cpu")
    
    print("Computing similarity scores...")
    similarities = F.cosine_similarity(candidate_embeddings, jd_embedding.unsqueeze(0), dim=1).cpu().tolist()
    
    # Combine scores with behavioral multiplier
    ranked_list = []
    for idx, candidate in enumerate(survived_candidates):
        sim_score = similarities[idx]
        signals = candidate.get("redrob_signals", {})
        multiplier = get_behavioral_multiplier(signals)
        final_score = sim_score * multiplier
        
        ranked_list.append({
            "candidate_id": candidate["candidate_id"],
            "score": final_score,
            "candidate": candidate
        })
        
    # Sort by final_score descending, then by candidate_id ascending for deterministic tie-breaking
    ranked_list.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    
    # Select top 100
    top_100 = ranked_list[:100]
    
    # Generate CSV output
    print(f"Writing top 100 recommendations to {output_path}...")
    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_idx, item in enumerate(top_100, 1):
            cand_id = item["candidate_id"]
            score = item["score"]
            candidate_obj = item["candidate"]
            reasoning = generate_reasoning(candidate_obj, score)
            writer.writerow([cand_id, rank_idx, round(score, 6), reasoning])
            
    print("Execution complete!")

def main():
    parser = argparse.ArgumentParser(description="Offline Candidate Discovery & Ranking System")
    parser.add_argument(
        "--candidates",
        type=str,
        default="./knowledge-base/India_runs_data_and_ai_challenge/candidates.jsonl",
        help="Path to candidates.jsonl or candidates.jsonl.gz"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="./models/all-MiniLM-L6-v2",
        help="Path to local SentenceTransformer model"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="./team_xxx.csv",
        help="Output CSV file path"
    )
    args = parser.parse_args()
    
    if not os.path.exists(args.candidates):
        gz_fallback = args.candidates + ".gz"
        if os.path.exists(gz_fallback):
            args.candidates = gz_fallback
        else:
            # Try searching in local directory or fall back to knowledge base location
            kb_fallback = "./knowledge-base/India_runs_data_and_ai_challenge/candidates.jsonl"
            if os.path.exists(kb_fallback):
                args.candidates = kb_fallback
            elif os.path.exists(kb_fallback + ".gz"):
                args.candidates = kb_fallback + ".gz"
            else:
                print(f"Error: Candidates file not found at {args.candidates}")
                sys.exit(1)
                
    if not os.path.exists(args.model):
        print(f"Error: Model directory not found at {args.model}")
        sys.exit(1)
        
    start_time = datetime.now()
    process_candidates(args.candidates, args.model, args.out)
    end_time = datetime.now()
    print(f"Total pipeline execution time: {end_time - start_time}")

if __name__ == "__main__":
    main()
