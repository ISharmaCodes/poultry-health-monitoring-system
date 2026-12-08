from datetime import datetime

import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image
import io

from app.classification.classifier import PoultryClassifier
from app.risk.environment import EnvironmentRisk
from app.risk.evidence import EvidenceState
from app.risk.threshold import AdaptiveThreshold
from app.database.database import get_connection
from app.detection.frame_policy import FramePolicy


router = APIRouter(prefix="/api", tags=["Prediction"])

# Load the model once when the API starts
classifier = PoultryClassifier()

# One evidence state for our simulated camera/pen
evidence_states = {}
frame_policies = {}


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    camera_id: str = "camera_1",
    temperature: float = 26.0,
    humidity: float = 55.0,
    ammonia: float = 5.0
):
    try:
        # --------------------------------------------
        # 1. Read uploaded image
        # --------------------------------------------

        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        # --------------------------------------------
        # 2. Resize to model input
        # --------------------------------------------

        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        # --------------------------------------------
        # 3. CNN prediction
        # --------------------------------------------

        prediction = classifier.predict(
            image_array
        )

        # --------------------------------------------
        # 4. Environmental risk
        # --------------------------------------------

        environment_risk = EnvironmentRisk.calculate(
            temperature=temperature,
            humidity=humidity,
            ammonia=ammonia
        )

        # --------------------------------------------
        # 5. Update temporal evidence
        # --------------------------------------------

        if camera_id not in evidence_states:
           evidence_states[camera_id] = EvidenceState()

        evidence = evidence_states[camera_id].update(
           disease_class=prediction["predicted_class"],
           confidence=prediction["confidence"],
           uncertainty=prediction["uncertainty"],
           environment_risk=environment_risk,
           timestamp=datetime.now()
        )

        # --------------------------------------------
        # 6. Adaptive threshold
        # --------------------------------------------

        decision = AdaptiveThreshold.should_alert(
            evidence=evidence["evidence"],
            environment_risk=environment_risk
        )

        # Save observation to SQLite
        connection = get_connection()

        connection.execute(
            """
            INSERT INTO observations (
                timestamp,
                camera_id,
                predicted_class,
                confidence,
                uncertainty,
                temperature,
                humidity,
                ammonia,
                environment_risk,
                temporal_evidence,
                alert_threshold,
                alert_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                camera_id,
                prediction["predicted_class"],
                prediction["confidence"],
                prediction["uncertainty"],
                temperature,
                humidity,
                ammonia,
                environment_risk,
                evidence["evidence"],
                decision["threshold"],
                int(decision["alert"])
            )
        )

        connection.commit()
        connection.close()

        # --------------------------------------------
        # 7. Final response
        # --------------------------------------------

        return {
            "timestamp": datetime.now().isoformat(),

            "camera_id": camera_id,

            "prediction": prediction,

            "environment": {
                "temperature": temperature,
                "humidity": humidity,
                "ammonia": ammonia,
                "risk": environment_risk
            },

            "temporal_evidence": evidence,

            "risk_decision": decision
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@router.get("/history")
def get_history():
    connection = get_connection()

    rows = connection.execute(
        """
        SELECT *
        FROM observations
        ORDER BY id DESC
        """
    ).fetchall()

    connection.close()

    return [dict(row) for row in rows]

@router.post("/monitor")
async def monitor(
    file: UploadFile = File(...),
    camera_id: str = "camera_1",
    temperature: float = 26.0,
    humidity: float = 55.0,
    ammonia: float = 5.0
):
    """
    Simulated edge monitoring endpoint.

    The uploaded image represents an incoming camera frame.
    FramePolicy determines whether the frame should be processed.
    """

    from datetime import datetime

    current_time = datetime.now()

    if camera_id not in frame_policies:
        frame_policies[camera_id] = FramePolicy(
            interval_seconds=10
        )

    policy = frame_policies[camera_id]

    if not policy.should_process(current_time):
        return {
            "processed": False,
            "camera_id": camera_id,
            "message": "Frame skipped by edge sampling policy."
        }

    policy.mark_processed(current_time)

    # Reuse the existing prediction pipeline
    contents = await file.read()

    image = Image.open(
        io.BytesIO(contents)
    ).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    prediction = classifier.predict(image_array)

    environment_risk = EnvironmentRisk.calculate(
        temperature=temperature,
        humidity=humidity,
        ammonia=ammonia
    )

    if camera_id not in evidence_states:
        evidence_states[camera_id] = EvidenceState()

    evidence = evidence_states[camera_id].update(
        disease_class=prediction["predicted_class"],
        confidence=prediction["confidence"],
        uncertainty=prediction["uncertainty"],
        environment_risk=environment_risk,
        timestamp=current_time
    )

    decision = AdaptiveThreshold.should_alert(
        evidence=evidence["evidence"],
        environment_risk=environment_risk
    )

    connection = get_connection()

    connection.execute(
        """
        INSERT INTO observations (
            timestamp,
            camera_id,
            predicted_class,
            confidence,
            uncertainty,
            temperature,
            humidity,
            ammonia,
            environment_risk,
            temporal_evidence,
            alert_threshold,
            alert_status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            current_time.isoformat(),
            camera_id,
            prediction["predicted_class"],
            prediction["confidence"],
            prediction["uncertainty"],
            temperature,
            humidity,
            ammonia,
            environment_risk,
            evidence["evidence"],
            decision["threshold"],
            int(decision["alert"])
        )
    )

    connection.commit()
    connection.close()

    return {
        "processed": True,
        "camera_id": camera_id,
        "prediction": prediction,
        "environment": {
            "temperature": temperature,
            "humidity": humidity,
            "ammonia": ammonia,
            "risk": environment_risk
        },
        "temporal_evidence": evidence,
        "risk_decision": decision,
        "storage": {
            "image_saved": False,
            "metadata_saved": True
        }
    }