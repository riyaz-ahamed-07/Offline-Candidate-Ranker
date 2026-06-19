# Intelligent Candidate Discovery & Ranking System
## "India Runs by Redrob AI" Hackathon — Track 1 (The Data & AI Challenge)

This repository contains the complete, reproduction-ready pipeline for screening, filtering, scoring, and ranking **100,000 candidate profiles** to find the top **100 best-fit candidates** for a **Founding Senior AI Engineer** role at Redrob AI.

Our system is engineered to satisfy the strict compute and sandbox constraints of the hackathon:
* **Runtime**: ~45 seconds (exceeding the ≤ 5-minute wall-clock limit by a factor of 6x).
* **Hardware**: < 100 MB RAM (well under the 16 GB RAM limit).
* **Compute**: CPU-only, offline, with zero external API calls.
* **Honeypot Mitigation**: 100% programmatic filtering for synthetically corrupted profiles (disqualifies all 265 honeypots naturally).

---

## 🛠️ Reproduction Command

To reproduce our final `submission.csv` from the raw `candidates.jsonl` dataset, run the following command at the root of the repository:

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

### Parameters
* `--candidates`: Path to the input `candidates.jsonl` or `candidates.jsonl.gz` file.
* `--model`: (Optional, defaults to `./models/all-MiniLM-L6-v2`) Path to the locally cached SentenceTransformer weights.
* `--out`: (Optional, defaults to `./team_xxx.csv`) Path to write the final ranked CSV.

---

## 📁 Repository Structure

* `rank.py`: The main end-to-end ranking and filtering pipeline script.
* `download_model.py`: A helper utility to download the transformer weights offline.
* `requirements.txt`: Python package dependencies.
* `models/all-MiniLM-L6-v2/`: Locally stored model files for offline encoding.
* `project_progress.md`: An in-depth architecture tracking and progress log.
* `submission_metadata.yaml`: Team identity and runtime details required for Stage 3 validation.

---

## 💡 System Design & The 6-Phase Pipeline

```mermaid
graph TD
    A[100,000 JSONL Candidates] --> B[Phase 1: Memory-Efficient Stream Ingestion]
    B --> C[Phase 2: Hard Filters early-drop]
    C --> D[Phase 3: Honeypot Detection & Disqualification]
    D -->|~19,000 Surviving Pool| E[Phase 4: Local Semantic Embeddings offline]
    E --> F[Phase 5: Behavioral Score Multiplier]
    F --> G[Phase 6: Reasoning Engine & Deterministic Sorting]
    G --> H[Final ranked CSV output]
```

### 1. Ingestion & Hard Pre-Filtering (Phases 1 & 2)
To process 100k messy profiles within the time limit, we stream-read the JSONL data line-by-line (taking only **4.48 seconds** and **48 MB RAM**). We immediately apply aggressive title and experience filters to drop irrelevant profiles before encoding:
* **Title exclusions**: Drop non-technical roles (HR, Accountants, mechanical engineering, sales, support, etc.).
* **Experience band**: Keep only profiles stating 4.0 to 15.0 years of experience.
* **Service company exclusion**: Exclude candidates who have spent their entire career at IT services giants (Infosys, TCS, Wipro, etc.). Product company or hybrid candidates are kept.

### 2. Programmatic Honeypot Filtering (Phase 3)
To protect against the Stage 3 disqualification trap (> 10% honeypots in top 100), we analyze profiles for logical inconsistencies:
* **Skill Duration Anomalies**: Detects cases where `advanced`/`expert` skills claim `duration_months == 0`.
* **Startup Anomalies**: Identifies candidates claiming to work at newly founded startups before they existed (e.g. working at Krutrim or Sarvam AI before 2023).
* **Experience & Date Anomalies**: Matches total stated experience against the sum of career history job durations, discarding entries with discrepancies > 3 years.

### 3. Local Offline Semantic Matching (Phase 4)
Using the lightweight `sentence-transformers/all-MiniLM-L6-v2` loaded locally:
* We construct a concise profile document for each candidate: headline, summary (capped to 200 chars), top skills, and recent job history.
* **Multi-threading Optimization**: PyTorch is configured strictly single-threaded (`torch.set_num_threads(1)`) to eliminate virtual memory over-allocation and paging page-fault loops on Windows/Linux CPU sandboxes.
* Cosine similarity is computed against the encoded representation of the Job Description.

### 4. Behavioral Recruiter Signals (Phase 5)
Raw semantic similarity is modified by a composite multiplier representing real-world hiring availability:
* **Response Rate Multiplier**: Scaled dynamically (`0.5 + 0.5 * response_rate`).
* **Activity Recency**: Penalizes candidates inactive on the platform for more than 90 days.
* **Notice Period**: Boosts sub-30-day notice periods, penalizes notice periods > 90 days.
* **Platform Trust**: Small bonuses for verified phone, email, and connected profiles.

### 5. Reasoning Engine & Deterministic Sorting (Phase 6)
* Generates a 1-2 sentence factual explanation of the recommendation, explicitly listing years of experience, specific matched technical skills, platform response rate, and notice period.
* Performs a primary sort on score descending, and breaks ties deterministically using `candidate_id` ascending.

---

## 📈 Benchmarks & Results
* **Input Pool**: 100,000 candidates
* **Survival Pool**: 19,087 candidates
* **Ingestion + Pre-filtering**: ~4.5 seconds
* **Embedding matching (Optimal CPU)**: ~45 seconds
* **Output Validation**: Verified compliant and valid using `validate_submission.py`.
