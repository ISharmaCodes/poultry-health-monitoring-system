class EnvironmentRisk:

    @staticmethod
    def calculate(temperature, humidity, ammonia):
        """
        Calculate a normalized environmental risk score (0 to 1).

        This is a simulation for the MVP.
        """

        risk = 0.0

        # Temperature risk
        if temperature >= 32:
            risk += 0.35
        elif temperature >= 30:
            risk += 0.20
        elif temperature >= 28:
            risk += 0.10

        # Humidity risk
        if humidity >= 80:
            risk += 0.30
        elif humidity >= 70:
            risk += 0.20
        elif humidity >= 60:
            risk += 0.10

        # Ammonia risk
        if ammonia >= 25:
            risk += 0.35
        elif ammonia >= 15:
            risk += 0.20
        elif ammonia >= 10:
            risk += 0.10

        return min(risk, 1.0)