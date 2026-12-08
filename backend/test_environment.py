from app.risk.environment import EnvironmentRisk


normal = EnvironmentRisk.calculate(
    temperature=26,
    humidity=55,
    ammonia=5
)

stress = EnvironmentRisk.calculate(
    temperature=33,
    humidity=82,
    ammonia=30
)

print("Normal environment risk:", round(normal, 3))
print("Stress environment risk:", round(stress, 3))