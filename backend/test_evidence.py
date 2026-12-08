from datetime import datetime, timedelta

from app.risk.evidence import EvidenceState


state = EvidenceState()

start_time = datetime.now()

print("\n========== TEMPORAL EVIDENCE TEST ==========")

# Observation 1
result = state.update(
    disease_class="Fowlpox",
    confidence=0.75,
    uncertainty=0.20,
    environment_risk=0.20,
    timestamp=start_time
)

print("\nObservation 1 - Fowlpox")
print(result)

# Observation 2: same disease
result = state.update(
    disease_class="Fowlpox",
    confidence=0.78,
    uncertainty=0.18,
    environment_risk=0.30,
    timestamp=start_time + timedelta(minutes=2)
)

print("\nObservation 2 - Fowlpox")
print(result)

# Observation 3: different disease
result = state.update(
    disease_class="Coryza",
    confidence=0.70,
    uncertainty=0.25,
    environment_risk=0.50,
    timestamp=start_time + timedelta(minutes=4)
)

print("\nObservation 3 - Coryza")
print(result)

# Observation 4: Fowlpox again
result = state.update(
    disease_class="Fowlpox",
    confidence=0.82,
    uncertainty=0.15,
    environment_risk=0.70,
    timestamp=start_time + timedelta(minutes=6)
)

print("\nObservation 4 - Fowlpox")
print(result)

print("\n========== FINAL STATE ==========")
print("Evidence by class:")
print(state.evidence_by_class)

print("Strongest class:", result["strongest_class"])
print("Strongest evidence:", result["evidence"])

print("================================")