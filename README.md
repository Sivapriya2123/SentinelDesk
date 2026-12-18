# SentinelDesk

Multilingual (English and German) support ticket triage. It answers routine tickets straight from past resolutions, drafts grounded and cited replies for the rest, and sends risky tickets to a human.

I first built this as a team at the GDG Boston × Northeastern University AI Hackathon (November 2026), then rebuilt it solo from scratch to go deeper into one idea from the winning team: **let cheap, predictable steps do most of the work, so the LLM has very little left to guess.**

## How it works

```mermaid
flowchart LR
  T[Ticket] --> PII[Mask PII] --> L[Detect language] --> C[TF-IDF classifier]
  T --> E[e5 embedding] --> F[FAISS: 10 similar past tickets]
  C --> V[Precedent voting]
  F --> V
  V --> G{Escalation gate}
  F --> B[Burst detector]
  B --> G
  G -- hard rule --> ESC[ESCALATE: human]
  G -- soft rule --> REV[REVIEW: LLM draft, human checks]
  G -- safe, near-identical precedent --> RU[REUSE: past answer, no LLM]
  G -- safe --> AD[ADAPT: LLM rewrites given facts]
  REV --> CH[Grounding checks]
  AD --> CH
  CH -- fails --> ESC
```

1. **Triage:** a TF-IDF + logistic regression classifier predicts type, queue and priority, with temperature-calibrated confidence.
2. **Precedent voting:** the 10 most similar resolved tickets (multilingual-e5 + FAISS) vote on the same labels, closer tickets counting more. The vote is blended with the classifier, and the blend is re-calibrated.
3. **Escalation gate**, with the same rule functions used live and in tuning:
   - Hard stops, where the LLM is never called: high or critical priority incidents, outage language on a serious ticket, an outage burst, no close precedent, refund, legal, destructive or credential requests, prompt injection.
   - Soft rules, where a human reviews a draft: low confidence, a weak precedent, a pricing question past answers do not cover.
4. **Tiered resolution:** REUSE sends a near-identical past answer with no LLM call. ADAPT asks Gemini to rewrite only the facts it is given.
5. **Grounding checks** in plain Python: every citation must be a retrieved ticket; money, percentages and durations must appear in past answers or the customer's own ticket; no promise words a past answer did not make; no template placeholders. A failing draft gets one retry with the problems fed back, then escalates.
6. **Burst detection:** 3 or more similar urgent reports within 15 minutes become one major incident. Similarity is measured after subtracting the average ticket embedding: raw e5 scores rate 28% of random, unrelated incident pairs as similar, while centered scores rate 0.26%. The banner names the words and queue the reports share (for example "EMR / system / VPN") and stays up while the outage's reports are still in the window.

## Results

Held-out test set: 12,353 tickets never used for training or tuning. "Unseen" means the exact ticket text is not in the knowledge base (21% of test tickets are exact copies, so that column is the honest one).

| Metric | All test | Unseen only |
|---|---|---|
| High-priority incident recall (1,692 high or critical incidents) | 92.0% | 89.0% |
| Type accuracy (classifier alone: 88.2%) | 93.5% | 91.0% |
| Queue accuracy (classifier alone: 62.4%) | 77.9% | 73.4% |
| Priority accuracy (classifier alone: 73.6%) | 82.2% | 77.8% |
| Answered with no LLM call (REUSE) | 21.9% | 14.1% |
| REUSE precision (closest ticket had the right queue and type) | 96.7% | 93.4% |
| Tickets a human touches | 36.0% | |

On the tickets the gate lets through, accuracy is 95.1% (type), 86.2% (priority) and 81.3% (queue). Calibration error (ECE) is 0.023, 0.073 and 0.045. In a 30-ticket pipeline sample, all 15 LLM drafts passed the grounding checks (a small sample), with a median latency of 0.6 s (2.1 s for the slowest 5%).

## Keeping the evaluation honest

- The 80/20 split from the problem statement is locked, and only `scripts/evaluate.py` reads test labels. A test fails if any other file does.
- The validation split is duplicate-aware: copies of a ticket never land on both sides.
- Tuning searches a train-only index, so no validation ticket can find itself.
- Accuracy is reported next to macro F1. Queue macro F1 is 0.93, but the four biggest queues overlap heavily and score far lower, which accuracy shows.
- Template and REUSE drafts always pass the checks, so the grounded rate counts real LLM drafts only.

## Run it

```bash
make setup                                  # pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key" > .env       # free key from Google AI Studio
make all                                    # data, train, index, tune, evaluate, test (about 15 min)
make app                                    # Streamlit console at http://localhost:8501
make api                                    # REST API, docs at http://localhost:8000/docs
```

Without a Gemini key, REUSE still works and ADAPT falls back to a cited template. Optional backups: `GEMINI_FALLBACKS=model-a,model-b` in `.env`.

```bash
curl -X POST localhost:8000/triage -H "Content-Type: application/json" \
  -d '{"subject": "VPN down", "body": "The VPN is down for all staff since 9am."}'
```

To see burst detection, click **Simulate outage** in the console (or call `POST /burst/simulate`). It sends the same VPN outage four times in English and German, and the German reports join the English ones in one major incident. `make data` also prints a fingerprint of the split, so you can confirm you have exactly the same data.

Docker, after `make all`: `docker build -t sentineldesk . && docker run -p 8501:8501 -e GEMINI_API_KEY=your_key sentineldesk`

## Project layout

```
sentineldesk/   data, pii, lang, triage, calibration, retrieval, voting,
                escalation, burst, llm, generator, validator, pipeline
scripts/        train_baseline, calibrate, build_index, tune_voting, tune_gate, evaluate
tests/          70 tests, including leakage, gate, voting, validator, burst, API and hand-written edge cases
app.py          Streamlit operator console
api.py          FastAPI service
```

## Limitations

- The dataset is synthetic. Hand-written tickets score lower similarity than dataset tickets, so the thresholds would need retuning on real traffic.
- Outage, injection and risky-intent rules are English and German keyword patterns, so paraphrases can slip through.
- PII masking is regex only: emails, phones, account numbers, IBANs, cards and IPs, but not names or postal addresses.
- The LLM sample is small, and the Gemini free tier is rate-limited.
- Burst detection is in memory and single process.

## Dataset

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets): about 61,800 English and German support tickets with type, queue, priority and the agent's answer.
