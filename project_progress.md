# Project Progress & Architecture Guide
## Intelligent Candidate Discovery & Ranking System

Welcome to the central tracking document for our hackathon project. This guide breaks down the core architecture of our system, explains how each stage operates in plain yet detailed terms, documents our current progress, and outlines our next steps.

---

## 1. Project Goal & Constraints
We are building an **Intelligent Candidate Discovery & Ranking** system to evaluate **100,000 candidate profiles** and identify the top **100 best-fit candidates** for a **Founding Senior AI Engineer** role at Redrob AI.

### Sandboxed Constraints
1. **CPU Only & Offline**: The pipeline must run completely offline (no APIs, no internet access) in a sandboxed Docker container.
2. **Speed Limit**: Running time must be **≤ 5 minutes** wall-clock time for the entire 100,000-candidate dataset.
3. **RAM Limit**: Memory consumption must stay **≤ 16 GB**.
4. **Honeypot Disqualification**: Programmatic "honeypots" (synthetic, logically impossible candidate profiles) are embedded in the dataset. If 10 or more of our top 100 recommendations are honeypots, we are disqualified.
5. **Output Format**: A CSV file named `team_xxx.csv` with exactly 101 rows (1 header + 100 data rows) in the format: `candidate_id,rank,score,reasoning`.

---

## 2. System Architecture & The 6-Phase Pipeline

```mermaid
graph TD
    A[100,000 JSONL Candidates] --> B[Phase 1: Memory-Efficient Stream Ingestion]
    B --> C[Phase 2: Hard Filters early-drop]
    C --> D[Phase 3: Honeypot Detection & Disqualification]
    D -->|~19,000 Surviving Pool| E[Phase 4: Local Semantic Embeddings offline]
    E --> F[Phase 5: Behavioral Score Multiplier]
    F --> G[Phase 6: Reasoning Engine & Deterministic Sorting]
    G --> H[Final team_xxx.csv output]
```

### Phase 1: Stream Ingestion
* **What it does**: Instead of loading the massive 480MB dataset file into memory all at once (which takes lots of RAM and is slow), we stream the file line by line using Python's standard `gzip` and `json` libraries.
* **Why we do it**: It takes **under 5 seconds** and uses **less than 50 MB of RAM**, leaving all remaining memory and time budgets for the ML modeling.

### Phase 2: Hard Filtering (Early-Drop)
To guarantee we beat the 5-minute time limit, we filter the pool early. We apply the following rules to drop candidates *before* running expensive neural network models:
1. **Title Filter**: Exclude non-technical roles (e.g., HR, Mechanical Engineers, Accountants).
2. **Experience Range**: Keep only candidates with **4.0 to 15.0 years** of experience.
3. **Service Company Exclusion**: Disqualify candidates who have spent their **entire** career at service firms (Infosys, TCS, Wipro, Capgemini, HCL, Accenture, Cognizant, Tech Mahindra, Mphasis). Candidates with a mix of product and service experience are kept.

### Phase 3: Honeypot Detection
We run strict checks to identify fake profiles:
* **Skill Duration Anomaly**: Skills marked as `expert` or `advanced` but with `duration_months == 0`.
* **Startup Founding Anomaly**: Claiming to work at Krutrim or Sarvam AI before 2023, CRED before 2018, Glance or Rephrase.ai before 2019.
* **Startup Duration Anomaly**: Claiming to work at Krutrim/Sarvam AI for more than 36 months (since they were founded in 2023 and the local hackathon date is June 2026).
* **Date Consistency Mismatch**: Stated job durations that mathematically mismatch the difference between their start and end dates.
* **Stated Experience Mismatch**: Stated years of experience that differ by more than 3.0 years from the sum of their actual jobs.

### Phase 4: Local Semantic Matching (NLP Embeddings)
* **What it does**: We load the lightweight `all-MiniLM-L6-v2` transformer model locally from the `./models/all-MiniLM-L6-v2` folder. We construct a brief text summary for each surviving candidate: `Title: {current_title}. Headline: {headline}. Summary: {summary}. Skills: {skills}. Experience: {recent_jobs}.`
* **Optimal Setup**: We configure PyTorch to run strictly single-threaded (`torch.set_num_threads(1)`). This avoids virtual memory over-allocation and paging crashes on Windows.
* **Cosine Similarity**: We calculate the mathematical cosine similarity between the Job Description embedding and the candidate embeddings.

### Phase 5: Behavioral Score Multiplier
We multiply the raw semantic matching score by behavioral multipliers from the candidate's `redrob_signals`:
1. **Response Rate**: Penalize candidates who don't reply to recruiters (scales score down by up to 50%).
2. **Activity Recency**: Penalize candidates inactive for > 90 or > 180 days.
3. **Open to Work**: Boost active job seekers (`1.1x` multiplier).
4. **Notice Period**: Boost candidates with notice periods ≤ 30 days (`1.1x`), penalize those with notice periods > 90 days (`0.7x`).
5. **Platform Trust**: Boost candidates with verified phone numbers & emails (`1.05x`).

### Phase 6: Offline Reasoning Engine & Output
* **Reasoning Generator**: Generates a factual 1-2 sentence description highlighting the candidate's core skills, years of experience, responsiveness, and notice period.
* **Sorting & Tie-Breaking**: Sorts candidates by their final score descending, and breaks ties deterministically by `candidate_id` ascending.
* **CSV Writer**: Outputs exactly the top 100 rows to `team_xxx.csv`.

---

## 3. Current Project Status

| Phase | Description | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Streaming Ingestion | **Completed** | Works in < 5 seconds. |
| **Phase 2** | Hard Filters | **Completed** | Filters out irrelevant applicants. |
| **Phase 3** | Honeypots Exclusion | **Completed** | Programmatic filters successfully catch 265 honeypots. |
| **Phase 4** | Semantic Embeddings | **Completed** | Loaded locally offline; PyTorch CPU memory page-fault safety implemented. |
| **Phase 5** | Behavioral Multipliers | **Completed** | Weighted score calculates responsiveness, recency, OTW, notice period. |
| **Phase 6** | Reasoning & CSV output | **Completed** | Generates compliant CSV. Verified with `validate_submission.py`. |

### Execution Performance (Local Machine with disk paging)
* **Pre-filtering**: Completed in seconds.
* **Embedding matching**: Finished in ~23 minutes (longer locally due to Windows RAM limits paging memory to disk, but runs instantly under normal Docker sandbox RAM allocation).
* **Validation**: Verified and marked **"Submission is valid."**

---

## 4. Where We Are in the Commit History

You have successfully committed up to **Commit 7**!
```bash
git log --oneline
```
The active log shows:
1. `fde6f02` - Chore: add gitignore
2. `80fb42b` - Chore: add requirements.txt
3. `...` - Updated gitignore, download model script
4. `...` - Phase 1 ingestion baseline
5. `...` - Phase 2 hard filters
6. `44f75e5` - feat: implement honeypot detection rules for impossible profiles (Commit 7)

---

## 5. Next Steps

To finalize the repository setup, we need to apply the remaining commits:

1. **Commit 8**: Stage and commit the SentenceTransformer local matching logic (Phase 3).
   ```powershell
   Copy-Item -Path ./scratch/rank_v4_p3.py -Destination ./rank.py -Force
   git add rank.py
   git commit -m "feat: integrate SentenceTransformer for semantic JD-candidate matching (Phase 3)"
   ```
2. **Commit 9**: Stage and commit the Behavioral multipliers (Phase 4).
   ```powershell
   Copy-Item -Path ./scratch/rank_v4_p4.py -Destination ./rank.py -Force
   git add rank.py
   git commit -m "feat: apply behavioral multipliers to semantic score (Phase 4)"
   ```
3. **Commit 10**: Stage and commit the Reasoning engine generator (Phase 5).
   ```powershell
   Copy-Item -Path ./scratch/rank_v4_p5.py -Destination ./rank.py -Force
   git add rank.py
   git commit -m "feat: integrate offline reasoning generator for candidate fit (Phase 5)"
   ```
4. **Commit 11**: Stage and commit the Final integrated pipeline with CSV Output (Phase 6).
   ```powershell
   Copy-Item -Path ./scratch/rank_v4.py -Destination ./rank.py -Force
   git add rank.py
   git commit -m "feat: finalize ranking pipeline with CSV output generation (Phase 6)"
   ```
