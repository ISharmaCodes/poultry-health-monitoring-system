import math


class EvidenceState:

    def __init__(self):
        self.evidence_by_class = {}
        self.observations = 0
        self.last_timestamp = None
        self.last_class = None

    def update(
        self,
        disease_class,
        confidence,
        uncertainty,
        environment_risk,
        timestamp
    ):
        """
        Update disease evidence over time.

        Evidence is influenced by:
        - classifier confidence
        - model uncertainty
        - environmental risk
        - time decay
        - class consistency
        """

        # --------------------------------------------
        # 1. Apply time decay to existing evidence
        # --------------------------------------------

        decay = 1.0

        if self.last_timestamp is not None:
            elapsed_seconds = (
                timestamp - self.last_timestamp
            ).total_seconds()

            half_life = 600  # 10 minutes

            decay = math.exp(
                -math.log(2) * elapsed_seconds / half_life
            )

            for class_name in self.evidence_by_class:
                self.evidence_by_class[class_name] *= decay

        # --------------------------------------------
        # 2. Calculate uncertainty weight
        # --------------------------------------------

        uncertainty_weight = 1.0 - uncertainty

        # --------------------------------------------
        # 3. Calculate environmental boost
        # --------------------------------------------

        environment_boost = 1.0 + (
            0.5 * environment_risk
        )

        # --------------------------------------------
        # 4. Calculate current observation evidence
        # --------------------------------------------

        observation_evidence = (
            confidence
            * uncertainty_weight
            * environment_boost
        )

        # --------------------------------------------
        # 5. Healthy observation
        # --------------------------------------------

        if disease_class.lower() == "healthy":

            # Reduce existing disease evidence.
            for class_name in self.evidence_by_class:
                self.evidence_by_class[class_name] *= 0.5

            observation_evidence = 0.0

        else:

            # ----------------------------------------
            # 6. Class consistency bonus
            # ----------------------------------------

            if self.last_class == disease_class:
                observation_evidence *= 1.2

            # Add evidence specifically to this disease.
            if disease_class not in self.evidence_by_class:
                self.evidence_by_class[disease_class] = 0.0

            self.evidence_by_class[disease_class] += (
                observation_evidence
            )

        # --------------------------------------------
        # 7. Update state
        # --------------------------------------------

        self.observations += 1
        self.last_timestamp = timestamp
        self.last_class = disease_class

        # Highest accumulated disease evidence
        if self.evidence_by_class:
            strongest_class = max(
                self.evidence_by_class,
                key=self.evidence_by_class.get
            )

            strongest_evidence = self.evidence_by_class[
                strongest_class
            ]
        else:
            strongest_class = "Healthy"
            strongest_evidence = 0.0

        return {
            "evidence": round(
                strongest_evidence,
                4
            ),

            "evidence_by_class": {
                class_name: round(
                    value,
                    4
                )
                for class_name, value
                in self.evidence_by_class.items()
            },

            "observations": self.observations,

            "last_class": self.last_class,

            "strongest_class": strongest_class,

            "decay": round(decay, 4),

            "uncertainty_weight": round(
                uncertainty_weight,
                4
            ),

            "environment_boost": round(
                environment_boost,
                4
            ),

            "observation_evidence": round(
                observation_evidence,
                4
            )
        }