"""Show the top matches for sample tickets, to judge the similarity threshold by eye."""
from sentineldesk.retrieval import Retriever

SAMPLES = [
    ("VPN down", "Our hospital VPN is down and doctors cannot reach the EMR system. Urgent!"),
    ("Passwort", "Ich habe mein Passwort vergessen und kann mich nicht anmelden. Bitte helfen."),
    ("", "How do I export my monthly invoices as PDF?"),
]

r = Retriever("train")
for subject, body in SAMPLES:
    print("=" * 80, f"\nQUERY: {subject} | {body}")
    for h in r.search(subject, body, 3):
        print(f"{h['score']:.3f} [{h['language']}] {h['queue']} | {h['subject'][:60]}")
        print(f"      answer: {h['answer'][:120].replace(chr(10), ' ')}")