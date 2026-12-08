import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import confusion_matrix


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "poultry_mobilenetv2.keras"
)

TEST_DIR = os.path.join(
    BASE_DIR,
    "data",
    "clean_dataset",
    "test"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = [
    "Healthy",
    "Bumblefoot",
    "Coryza",
    "CRD",
    "Fowlpox"
]

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# EXPERIMENT PARAMETERS
# ============================================================

# Baseline classifier threshold
CONFIDENCE_THRESHOLD = 0.80

# Temporal evidence threshold
TEMPORAL_THRESHOLD = 3.0

# Number of sequential observations per sample
OBSERVATIONS_PER_SEQUENCE = 5

# Environment scenarios
ENVIRONMENTS = {
    "low_risk": {
        "temperature": 26,
        "humidity": 55,
        "ammonia": 5
    },
    "high_risk": {
        "temperature": 32,
        "humidity": 80,
        "ammonia": 25
    }
}


# ============================================================
# ENVIRONMENT RISK
# ============================================================

def calculate_environment_risk(
    temperature,
    humidity,
    ammonia
):
    risk = 0.0

    if temperature >= 32:
        risk += 0.35
    elif temperature >= 30:
        risk += 0.20
    elif temperature >= 28:
        risk += 0.10

    if humidity >= 80:
        risk += 0.30
    elif humidity >= 70:
        risk += 0.20
    elif humidity >= 60:
        risk += 0.10

    if ammonia >= 25:
        risk += 0.35
    elif ammonia >= 15:
        risk += 0.20
    elif ammonia >= 10:
        risk += 0.10

    return min(risk, 1.0)


# ============================================================
# UNCERTAINTY
# ============================================================

def calculate_uncertainty(probabilities):

    epsilon = 1e-10

    entropy = -np.sum(
        probabilities *
        np.log(probabilities + epsilon)
    )

    max_entropy = np.log(len(probabilities))

    return entropy / max_entropy


# ============================================================
# ADAPTIVE THRESHOLD
# ============================================================

def calculate_adaptive_threshold(
    environment_risk
):

    if environment_risk >= 0.75:
        return 2.0

    elif environment_risk >= 0.50:
        return 2.3

    elif environment_risk >= 0.25:
        return 2.6

    else:
        return 3.0


# ============================================================
# TEMPORAL EVIDENCE
# ============================================================

def update_evidence(
    evidence_by_class,
    last_class,
    disease_class,
    confidence,
    uncertainty,
    environment_risk
):

    uncertainty_weight = 1.0 - uncertainty

    environment_boost = (
        1.0 +
        (0.5 * environment_risk)
    )

    observation_evidence = (
        confidence *
        uncertainty_weight *
        environment_boost
    )

    # Healthy observations reduce disease evidence
    if disease_class == "Healthy":

        for class_name in evidence_by_class:
            evidence_by_class[class_name] *= 0.5

        observation_evidence = 0.0

    else:

        # Repeated same-class observations receive
        # a consistency bonus.
        if last_class == disease_class:
            observation_evidence *= 1.2

        if disease_class not in evidence_by_class:
            evidence_by_class[disease_class] = 0.0

        evidence_by_class[disease_class] += (
            observation_evidence
        )

    if evidence_by_class:

        strongest_class = max(
            evidence_by_class,
            key=evidence_by_class.get
        )

        strongest_evidence = (
            evidence_by_class[
                strongest_class
            ]
        )

    else:

        strongest_class = "Healthy"
        strongest_evidence = 0.0

    return (
        evidence_by_class,
        disease_class,
        strongest_class,
        strongest_evidence
    )


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("INNOVATION EXPERIMENT")
print("=" * 70)

print()
print("Loading MobileNetV2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded.")
print()


# ============================================================
# LOAD TEST DATASET
# ============================================================

print("Loading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print()


# ============================================================
# GET MODEL PREDICTIONS
# ============================================================

print("Generating model predictions...")

all_probabilities = []
all_labels = []

for images, labels in test_dataset:

    probabilities = model.predict(
        images,
        verbose=0
    )

    all_probabilities.extend(
        probabilities
    )

    all_labels.extend(
        labels.numpy()
    )

all_probabilities = np.array(
    all_probabilities
)

all_labels = np.array(
    all_labels
)

print(
    f"Predictions generated for "
    f"{len(all_labels)} test images."
)

print()


# ============================================================
# EXPERIMENT FUNCTION
# ============================================================

def run_experiment(
    probabilities,
    environment_name
):

    environment = ENVIRONMENTS[
        environment_name
    ]

    environment_risk = calculate_environment_risk(
        environment["temperature"],
        environment["humidity"],
        environment["ammonia"]
    )

    adaptive_threshold = (
        calculate_adaptive_threshold(
            environment_risk
        )
    )

    baseline_alerts = 0
    temporal_alerts = 0
    full_alerts = 0

    baseline_detection_observations = []
    temporal_detection_observations = []
    full_detection_observations = []

    for probability_vector in probabilities:

        predicted_index = int(
            np.argmax(probability_vector)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probability_vector[
                predicted_index
            ]
        )

        uncertainty = calculate_uncertainty(
            probability_vector
        )

        # ----------------------------------------------------
        # 1. BASELINE
        # ----------------------------------------------------

        baseline_alert = (
            predicted_class != "Healthy"
            and
            confidence >= CONFIDENCE_THRESHOLD
        )

        if baseline_alert:

            baseline_alerts += 1

            baseline_detection_observations.append(
                1
            )

        else:

            baseline_detection_observations.append(
                0
            )

        # ----------------------------------------------------
        # 2. TEMPORAL ONLY
        # ----------------------------------------------------

        temporal_evidence = 0.0

        temporal_alert = False

        evidence_by_class = {}

        last_class = None

        detection_step = None

        for step in range(
            1,
            OBSERVATIONS_PER_SEQUENCE + 1
        ):

            (
                evidence_by_class,
                last_class,
                strongest_class,
                temporal_evidence
            ) = update_evidence(
                evidence_by_class,
                last_class,
                predicted_class,
                confidence,
                uncertainty,
                0.0
            )

            if (
                strongest_class != "Healthy"
                and
                temporal_evidence >= TEMPORAL_THRESHOLD
            ):

                temporal_alert = True

                detection_step = step

                break

        if temporal_alert:

            temporal_alerts += 1

            temporal_detection_observations.append(
                detection_step
            )

        # ----------------------------------------------------
        # 3. FULL PROPOSED METHOD
        # ----------------------------------------------------

        full_evidence = 0.0

        full_alert = False

        evidence_by_class = {}

        last_class = None

        detection_step = None

        for step in range(
            1,
            OBSERVATIONS_PER_SEQUENCE + 1
        ):

            (
                evidence_by_class,
                last_class,
                strongest_class,
                full_evidence
            ) = update_evidence(
                evidence_by_class,
                last_class,
                predicted_class,
                confidence,
                uncertainty,
                environment_risk
            )

            if (
                strongest_class != "Healthy"
                and
                full_evidence >= adaptive_threshold
            ):

                full_alert = True

                detection_step = step

                break

        if full_alert:

            full_alerts += 1

            full_detection_observations.append(
                detection_step
            )

    return {
        "environment_risk": environment_risk,
        "threshold": adaptive_threshold,
        "baseline_alerts": baseline_alerts,
        "temporal_alerts": temporal_alerts,
        "full_alerts": full_alerts,
        "baseline_detection_observations":
            baseline_detection_observations,
        "temporal_detection_observations":
            temporal_detection_observations,
        "full_detection_observations":
            full_detection_observations
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = {}

for environment_name in ENVIRONMENTS:

    print(
        f"Running scenario: "
        f"{environment_name}"
    )

    results[environment_name] = (
        run_experiment(
            all_probabilities,
            environment_name
        )
    )

    print("Complete.")
    print()


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("=" * 70)
print("EXPERIMENT RESULTS")
print("=" * 70)

for environment_name, result in results.items():

    print()
    print(
        f"ENVIRONMENT: "
        f"{environment_name.upper()}"
    )

    print("-" * 70)

    print(
        f"Environment risk: "
        f"{result['environment_risk']:.2f}"
    )

    print(
        f"Adaptive threshold: "
        f"{result['threshold']:.2f}"
    )

    print()

    print(
        f"Baseline alerts: "
        f"{result['baseline_alerts']}"
    )

    print(
        f"Temporal-only alerts: "
        f"{result['temporal_alerts']}"
    )

    print(
        f"Full proposed alerts: "
        f"{result['full_alerts']}"
    )

    # --------------------------------------------------------
    # Detection latency
    # --------------------------------------------------------

    if result[
        "temporal_detection_observations"
    ]:

        average_temporal_latency = np.mean(
            result[
                "temporal_detection_observations"
            ]
        )

        print(
            f"Average temporal detection "
            f"observation: "
            f"{average_temporal_latency:.2f}"
        )

    if result[
        "full_detection_observations"
    ]:

        average_full_latency = np.mean(
            result[
                "full_detection_observations"
            ]
        )

        print(
            f"Average full-method detection "
            f"observation: "
            f"{average_full_latency:.2f}"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print()
print(
    "The experiment compares a fixed-confidence "
    "baseline with temporal evidence accumulation "
    "and the full environment + uncertainty + "
    "temporal mechanism."
)

print()
print("Experiment complete.")
print("=" * 70)