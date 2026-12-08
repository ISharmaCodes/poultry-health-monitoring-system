class AdaptiveThreshold:

    @staticmethod
    def calculate(environment_risk):
        """
        Calculate the evidence threshold required for an alert.

        Higher environmental risk -> lower threshold
        Lower environmental risk  -> higher threshold
        """

        # Normal conditions:
        # require stronger accumulated evidence.

        if environment_risk >= 0.75:
            threshold = 2.0

        elif environment_risk >= 0.50:
            threshold = 2.3

        elif environment_risk >= 0.25:
            threshold = 2.6

        else:
            threshold = 3.0

        return threshold

    @staticmethod
    def should_alert(evidence, environment_risk):
        threshold = AdaptiveThreshold.calculate(
            environment_risk
        )

        alert = evidence >= threshold

        return {
            "alert": alert,
            "threshold": threshold,
            "evidence": round(evidence, 4),
            "environment_risk": round(
                environment_risk,
                4
            )
        }