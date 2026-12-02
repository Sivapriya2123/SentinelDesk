"""Quick end-to-end check on three sample tickets."""
from sentineldesk.pipeline import Pipeline

SAMPLES = [
    ("VPN down", "Our hospital VPN is down and doctors cannot reach the EMR system. Urgent!"),
    ("Passwort", "Ich habe mein Passwort vergessen und kann mich nicht anmelden. Bitte helfen."),
    ("", "How do I export my monthly invoices as PDF? My email is jane@example.com"),
]

pipe = Pipeline()
for subject, body in SAMPLES:
    r = pipe.run(subject, body)
    print("=" * 80)
    print(f"{subject or '(no subject)'} | lang={r['language']} | PII={r['pii_masked']}")
    print({t: (v["label"], round(v["confidence"], 2)) for t, v in r["triage"].items()})
    print("Status:", r["escalation"]["status"], r["escalation"]["reasons"])
    print("Top hit:", r["hits"][0]["ticket_id"], round(r["hits"][0]["score"], 3))
    if r["draft"]:
        print("Draft:", r["draft"]["reply"][:300], "| source:", r["draft"]["source"], r["draft"]["issues"])
    print("Latency ms:", r["latency_ms"])