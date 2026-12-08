from app.risk.threshold import AdaptiveThreshold


print("\n========== ADAPTIVE THRESHOLD TEST ==========")

test_risks = [0.0, 0.3, 0.6, 0.8]

for risk in test_risks:

    threshold = AdaptiveThreshold.calculate(risk)

    print(
        f"Environment risk: {risk:.1f} "
        f"→ Alert threshold: {threshold:.1f}"
    )


print("\nAlert decisions:")

evidence = 2.4

for risk in test_risks:

    result = AdaptiveThreshold.should_alert(
        evidence=evidence,
        environment_risk=risk
    )

    print(
        f"Risk={risk:.1f}, "
        f"Evidence={evidence:.1f} "
        f"→ Alert={result['alert']}"
    )

print("============================================")