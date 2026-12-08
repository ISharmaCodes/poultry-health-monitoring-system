import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  Video,
  Bird,
  Bell,
  History,
  FileText,
  Activity,
  AlertTriangle,
  ShieldCheck,
} from "lucide-react";
import "./App.css";

const dummyBirds = [
  {
    id: 17,
    disease: "Fowlpox",
    classificationConfidence: 74,
    identityConfidence: 91,
    risk: 72,
    status: "HIGH",
  },
  {
    id: 23,
    disease: "Healthy",
    classificationConfidence: 94,
    identityConfidence: 96,
    risk: 8,
    status: "LOW",
  },
  {
    id: 31,
    disease: "Healthy",
    classificationConfidence: 89,
    identityConfidence: 93,
    risk: 12,
    status: "LOW",
  },
  {
    id: 42,
    disease: "Coryza",
    classificationConfidence: 63,
    identityConfidence: 87,
    risk: 48,
    status: "MEDIUM",
  },
];

function App() {
  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [currentPage, setCurrentPage] = useState("Dashboard");
  const [latestResult, setLatestResult] = useState(null);
  const [history, setHistory] = useState([]);

  useEffect(() => {
  fetch("http://127.0.0.1:8000/api/history")
    .then((response) => response.json())
    .then((data) => {
      setHistory(data);
    })
    .catch((error) => {
      console.error("Could not load history:", error);
    });
}, []);

  useEffect(() => {
    fetch("http://127.0.0.1:8000/health")
      .then((response) => response.json())
      .then((data) => {
        setBackendStatus(data.status);
      })
      .catch(() => {
        setBackendStatus("Backend unavailable");
      });
  }, []);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="logo">
          <div className="logo-icon">🐔</div>

          <div>
            <h2>Poultry</h2>
            <span>Health Monitor</span>
          </div>
        </div>

        <nav>
          <button
            className={`nav-item ${currentPage === "Dashboard" ? "active" : ""
              }`}
            onClick={() => setCurrentPage("Dashboard")}
          >
            <LayoutDashboard size={20} />
            Dashboard
          </button>

          <button
            className={`nav-item ${currentPage === "Live Monitoring" ? "active" : ""
              }`}
            onClick={() => setCurrentPage("Live Monitoring")}
          >
            <Video size={20} />
            Live Monitoring
          </button>

          <button
            className={`nav-item ${currentPage === "Birds" ? "active" : ""}`}
            onClick={() => setCurrentPage("Birds")}
          >
            <Bird size={20} />
            Birds
          </button>

          <button
            className={`nav-item ${currentPage === "Alerts" ? "active" : ""}`}
            onClick={() => setCurrentPage("Alerts")}
          >
            <Bell size={20} />
            Alerts
          </button>

          <button
            className={`nav-item ${currentPage === "History" ? "active" : ""}`}
            onClick={() => setCurrentPage("History")}
          >
            <History size={20} />
            History
          </button>

          <button
            className={`nav-item ${currentPage === "Reports" ? "active" : ""}`}
            onClick={() => setCurrentPage("Reports")}
          >
            <FileText size={20} />
            Reports
          </button>
        </nav>

        <div className="system-status">
          <div className="status-dot"></div>

          <div>
            <strong>System Online</strong>
            <span>{backendStatus}</span>
          </div>
        </div>
      </aside>

      <main className="main-content">
        {currentPage === "Dashboard" && (
          <DashboardPage
            backendStatus={backendStatus}
            latestResult={latestResult}
          />
        )}

        {currentPage === "Live Monitoring" && (
          <LiveMonitoringPage
  birds={dummyBirds}
  setLatestResult={setLatestResult}
  setHistory={setHistory}
/>
        )}

        {currentPage === "Birds" && (
  <BirdsPage history={history} />
)}

        {currentPage === "Alerts" && (
          <AlertsPage
            birds={dummyBirds}
            latestResult={latestResult}
          />
        )}

        {currentPage === "History" && (
  <HistoryPage history={history} />
)}

        {currentPage === "Reports" && (
  <ReportsPage history={history} />
)}
      </main>
    </div>
  );
}


/* ---------------- Dashboard ---------------- */

function DashboardPage({ backendStatus, latestResult }) {
  return (
    <>
      <header className="topbar">
        <div>
          <h1>Dashboard</h1>
          <p>Real-time poultry health overview</p>
        </div>

        <div className="connection">
          <Activity size={18} />
          System Connected
        </div>
      </header>

      <section className="stats-grid">
        <StatCard
          icon={<Bird size={22} />}
          label="Camera"
          value={latestResult?.camera_id || "camera_1"}
        />

        <StatCard
          icon={<ShieldCheck size={22} />}
          label="Latest Class"
          value={latestResult?.prediction?.predicted_class || "No data"}
        />

        <StatCard
          icon={<AlertTriangle size={22} />}
          label="Evidence"
          value={
            latestResult
              ? latestResult.temporal_evidence.evidence.toFixed(2)
              : "0.00"
          }
        />

        <StatCard
          icon={<Bell size={22} />}
          label="Alert"
          value={
            latestResult?.risk_decision?.alert
              ? "ACTIVE"
              : "NORMAL"
          }
        />
      </section>

      <section className="dashboard-grid">
  <div className="alerts-card" style={{ gridColumn: "1 / -1" }}>
    <div className="card-header">
      <div>
        <h2>Alert Overview</h2>
        <p>Latest poultry health monitoring status</p>
      </div>
    </div>

    {latestResult ? (
      <div
        className={`alert-item ${
          latestResult.risk_decision.alert ? "high" : "low"
        }`}
      >
        <div>
          <strong>
            {latestResult.prediction.predicted_class}
          </strong>
          <span>
            Camera: {latestResult.camera_id} | Evidence:{" "}
            {latestResult.temporal_evidence.evidence.toFixed(2)}
          </span>
        </div>

        <span className="risk-label">
          {latestResult.risk_decision.alert ? "ALERT" : "NORMAL"}
        </span>
      </div>
    ) : (
      <div className="alert-item">
        <div>
          <strong>No monitoring results yet</strong>
          <span>
            Upload a poultry image in Live Monitoring to view the latest alert status.
          </span>
        </div>
      </div>
    )}
  </div>
</section>
    </>
  );
}


/* ---------------- Live Monitoring ---------------- */

function LiveMonitoringPage({
  birds,
  setLatestResult,
  setHistory,
}) {
  const [selectedBird, setSelectedBird] = useState(birds[0]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [result, setResult] = useState(null);
  const [observations, setObservations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [monitoring, setMonitoring] = useState(false);
  const [error, setError] = useState("");

  const predictOnce = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return null;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    const response = await fetch(
      "http://127.0.0.1:8000/api/predict?camera_id=camera_1&temperature=26&humidity=55&ammonia=5",
      {
        method: "POST",
        body: formData,
      }
    );

    if (!response.ok) {
      throw new Error("Prediction request failed.");
    }

    return await response.json();
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const data = await predictOnce();

      setResult(data);
      setLatestResult(data);

      setObservations([
        {
          number: 1,
          evidence: data.temporal_evidence.evidence,
          alert: data.risk_decision.alert,
        },
      ]);
    } catch (err) {
      setError(
        "Could not connect to the prediction service. Make sure the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleMonitoring = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return;
    }

    setMonitoring(true);
    setError("");
    setObservations([]);

    try {
      let latestResult = null;
      const newObservations = [];

      for (let i = 1; i <= 3; i++) {
        latestResult = await predictOnce();

        newObservations.push({
          number: i,
          evidence: latestResult.temporal_evidence.evidence,
          alert: latestResult.risk_decision.alert,
        });

        

        setObservations([...newObservations]);
        setResult(latestResult);
        setLatestResult(latestResult);

        if (i < 3) {
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
      }
    } catch (err) {
      setError(
        "Monitoring failed. Make sure the backend is running."
      );
    } finally {
      setMonitoring(false);
    }
  };

  return (
    <>
      <header className="topbar">
        <div>
          <h1>Live Monitoring</h1>
          <p>AI-powered poultry health monitoring</p>
        </div>

        <div className="connection">
          <span className="live-badge">● MONITORING</span>
        </div>
      </header>

      <section className="monitor-layout">

        <div className="live-camera-card">
          <div className="card-header">
            <div>
              <h2>Camera Feed</h2>
              <p>Upload a poultry image for AI analysis</p>
            </div>

            <span className="live-badge">● LIVE</span>
          </div>

          <div className="live-camera">

            {selectedFile ? (
              <img
                src={URL.createObjectURL(selectedFile)}
                alt="Selected poultry"
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                }}
              />
            ) : (
              <div className="camera-message">
                <Video size={36} />
                <p>Select a poultry image to begin monitoring</p>
              </div>
            )}

          </div>

          <div style={{ marginTop: "16px" }}>

            <input
              type="file"
              accept="image/*"
              onChange={(event) => {
                setSelectedFile(event.target.files[0]);
                setResult(null);
                setObservations([]);
                setError("");
              }}
            />

            <div style={{ marginTop: "12px", display: "flex", gap: "10px" }}>

              <button
                onClick={handlePredict}
                disabled={loading || monitoring || !selectedFile}
                style={{
                  padding: "10px 18px",
                  cursor:
                    loading || monitoring || !selectedFile
                      ? "not-allowed"
                      : "pointer",
                }}
              >
                {loading ? "Analyzing..." : "Analyze Image"}
              </button>

              <button
                onClick={handleMonitoring}
                disabled={loading || monitoring || !selectedFile}
                style={{
                  padding: "10px 18px",
                  cursor:
                    loading || monitoring || !selectedFile
                      ? "not-allowed"
                      : "pointer",
                }}
              >
                {monitoring
                  ? "Monitoring..."
                  : "Run 3 Observations"}
              </button>

            </div>
          </div>

          {error && (
            <p style={{ marginTop: "12px" }}>
              {error}
            </p>
          )}
        </div>

        <div className="summary-card">

          <h2>AI Analysis</h2>

          {!result && !loading && !monitoring && (
            <p>
              Upload an image and run an AI analysis.
            </p>
          )}

          {(loading || monitoring) && (
            <p>
              MobileNetV2 is analyzing the poultry image...
            </p>
          )}

          {result && (
            <>
              <div className="summary-row">
                <span>Prediction</span>
                <strong>
                  {result.prediction.predicted_class}
                </strong>
              </div>

              <div className="summary-row">
                <span>Confidence</span>
                <strong>
                  {(result.prediction.confidence * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="summary-row">
                <span>Uncertainty</span>
                <strong>
                  {(result.prediction.uncertainty * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="summary-row">
                <span>Environment Risk</span>
                <strong>
                  {(result.environment.risk * 100).toFixed(0)}%
                </strong>
              </div>

              <div className="summary-row">
                <span>Temporal Evidence</span>
                <strong>
                  {result.temporal_evidence.evidence.toFixed(2)}
                </strong>
              </div>

              <div className="summary-row">
                <span>Alert Threshold</span>
                <strong>
                  {result.risk_decision.threshold.toFixed(1)}
                </strong>
              </div>

              <div className="summary-row">
                <span>Alert Status</span>
                <strong>
                  {result.risk_decision.alert
                    ? "ALERT"
                    : "NORMAL"}
                </strong>
              </div>
            </>
          )}

        </div>

      </section>

      {observations.length > 0 && (
        <section className="bird-detail-card">

          <div className="card-header">
            <div>
              <h2>Temporal Monitoring</h2>
              <p>
                Repeated observations from camera_1
              </p>
            </div>

            <span
              className={`status-badge ${result?.risk_decision.alert
                  ? "high"
                  : "low"
                }`}
            >
              {result?.risk_decision.alert
                ? "ALERT"
                : "NORMAL"}
            </span>
          </div>

          <div className="bird-details-grid">

            {observations.map((observation) => (
              <div
                className="detail-box"
                key={observation.number}
              >
                <span>
                  Observation {observation.number}
                </span>

                <strong>
                  {observation.evidence.toFixed(2)}
                </strong>

                <small>
                  {observation.alert
                    ? "ALERT"
                    : "NORMAL"}
                </small>
              </div>
            ))}

          </div>

        </section>
      )}

      {result && (
        <section className="bird-detail-card">

          <div className="card-header">
            <div>
              <h2>AI Detection Result</h2>
              <p>
                Camera: {result.camera_id}
              </p>
            </div>

            <span
              className={`status-badge ${result.risk_decision.alert
                  ? "high"
                  : "low"
                }`}
            >
              {result.risk_decision.alert
                ? "ALERT"
                : "NORMAL"}
            </span>
          </div>

          <div className="bird-details-grid">

            <div className="detail-box">
              <span>Disease / Health Class</span>
              <strong>
                {result.prediction.predicted_class}
              </strong>
            </div>

            <div className="detail-box">
              <span>Classification Confidence</span>
              <strong>
                {(result.prediction.confidence * 100).toFixed(2)}%
              </strong>
            </div>

            <div className="detail-box">
              <span>Uncertainty</span>
              <strong>
                {(result.prediction.uncertainty * 100).toFixed(2)}%
              </strong>
            </div>

            <div className="detail-box">
              <span>Temporal Evidence</span>
              <strong>
                {result.temporal_evidence.evidence.toFixed(2)}
              </strong>
            </div>

            <div className="detail-box">
              <span>Temperature</span>
              <strong>
                {result.environment.temperature}°C
              </strong>
            </div>

            <div className="detail-box">
              <span>Humidity</span>
              <strong>
                {result.environment.humidity}%
              </strong>
            </div>

            <div className="detail-box">
              <span>Ammonia</span>
              <strong>
                {result.environment.ammonia}
              </strong>
            </div>

            <div className="detail-box">
              <span>Environment Risk</span>
              <strong>
                {(result.environment.risk * 100).toFixed(0)}%
              </strong>
            </div>

          </div>

        </section>
      )}
    </>
  );
}

/* ---------------- Birds ---------------- */

function BirdsPage({ history }) {
  const classData = {};

  history.forEach((item) => {
    const className = item.predicted_class;

    if (!classData[className]) {
      classData[className] = {
        observations: 0,
        alerts: 0,
        latestConfidence: 0,
      };
    }

    classData[className].observations += 1;

    if (item.alert_status === 1) {
      classData[className].alerts += 1;
    }

    classData[className].latestConfidence =
      item.confidence;
  });

  const classes = Object.entries(classData);

  return (
    <>
      <header className="topbar">
        <div>
          <h1>Health Classes</h1>
          <p>AI-detected poultry health conditions</p>
        </div>
      </header>

      <div className="birds-table-card">
        {classes.length === 0 ? (
          <div className="empty-page-card">
            <Bird size={42} />
            <h2>No Health Data Yet</h2>
            <p>
              Run poultry image analysis to populate this table.
            </p>
          </div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Health Class</th>
                <th>Latest Confidence</th>
                <th>Observations</th>
                <th>Alerts</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>
              {classes.map(([className, data]) => (
                <tr key={className}>
                  <td>{className}</td>

                  <td>
                    {(data.latestConfidence * 100).toFixed(2)}%
                  </td>

                  <td>{data.observations}</td>

                  <td>{data.alerts}</td>

                  <td>
                    <span
                      className={`status-badge ${
                        data.alerts > 0 ? "high" : "low"
                      }`}
                    >
                      {data.alerts > 0 ? "ALERT" : "NORMAL"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
/* ---------------- Alerts ---------------- */

function AlertsPage({ latestResult }) {
  return (
    <>
      <header className="topbar">
        <div>
          <h1>Alerts</h1>
          <p>Health risk notifications</p>
        </div>
      </header>

      <div className="alerts-page-card">
        {latestResult?.risk_decision?.alert ? (
          <div className="large-alert">
            <AlertTriangle size={28} />

            <div>
              <strong>
                {latestResult.prediction.predicted_class} detected
              </strong>

              <p>
                Camera {latestResult.camera_id} has accumulated
                {" "}
                {latestResult.temporal_evidence.evidence.toFixed(2)}
                {" "}
                temporal evidence.
              </p>

              <span>
                Confidence:{" "}
                {(latestResult.prediction.confidence * 100).toFixed(2)}%
                {" | "}
                Environment Risk:{" "}
                {(latestResult.environment.risk * 100).toFixed(0)}%
              </span>
            </div>

            <span className="status-badge high">
              ALERT
            </span>
          </div>
        ) : (
          <div className="empty-page-card">
            <ShieldCheck size={42} />

            <h2>No Active Alerts</h2>

            <p>
              No monitoring alert has been triggered.
            </p>
          </div>
        )}
      </div>
    </>
  );
}


/* ---------------- History ---------------- */

function HistoryPage({ history }) {
  return (
    <>
      <header className="topbar">
        <div>
          <h1>History</h1>
          <p>Historical monitoring observations</p>
        </div>
      </header>

      <div className="birds-table-card">
        {history.length === 0 ? (
          <div className="empty-page-card">
            <History size={42} />
            <h2>No observations yet</h2>
            <p>
              Historical monitoring observations will appear here once
              monitoring begins.
            </p>
          </div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Camera</th>
                <th>Class</th>
                <th>Confidence</th>
                <th>Evidence</th>
                <th>Environment Risk</th>
                <th>Status</th>
              </tr>
            </thead>

            <tbody>
              {history.map((item, index) => (
                <tr key={`${item.timestamp}-${index}`}>
                  <td>
                    {new Date(item.timestamp).toLocaleTimeString()}
                  </td>

                  <td>{item.camera_id}</td>

                  <td>
                    {item.predicted_class}
                  </td>

                  <td>
                    {(item.confidence * 100).toFixed(2)}%
                  </td>

                  <td>
                    {item.temporal_evidence.toFixed(2)}
                  </td>

                  <td>
                    {(item.environment_risk * 100).toFixed(0)}%
                  </td>

                  <td>
                    <span
                      className={`status-badge ${
                        item.alert_status === 1
                          ? "high"
                          : "low"
                      }`}
                    >
                      {item.alert_status === 1
                        ? "ALERT"
                        : "NORMAL"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

/* ---------------- Reports ---------------- */

function ReportsPage({ history }) {
  const totalObservations = history.length;

  const totalAlerts = history.filter(
    (item) => item.alert_status === 1
  ).length;

  const classesDetected = [
    ...new Set(
      history.map((item) => item.predicted_class)
    ),
  ];

  const latest = history[0];

  return (
    <>
      <header className="topbar">
        <div>
          <h1>Reports</h1>
          <p>Monitoring and health reports</p>
        </div>
      </header>

      {history.length === 0 ? (
        <div className="empty-page-card">
          <FileText size={42} />
          <h2>No Report Data</h2>
          <p>
            Run monitoring observations to generate a report.
          </p>
        </div>
      ) : (
        <>
          <section className="stats-grid">
            <StatCard
              icon={<Activity size={22} />}
              label="Total Observations"
              value={totalObservations}
            />

            <StatCard
              icon={<Bell size={22} />}
              label="Alerts Generated"
              value={totalAlerts}
            />

            <StatCard
              icon={<Bird size={22} />}
              label="Classes Detected"
              value={classesDetected.length}
            />

            <StatCard
              icon={<ShieldCheck size={22} />}
              label="Latest Status"
              value={
                latest.alert_status === 1
                  ? "ALERT"
                  : "NORMAL"
              }
            />
          </section>

          <section className="bird-detail-card">
            <div className="card-header">
              <div>
                <h2>Latest Monitoring Report</h2>
                <p>
                  Most recent AI monitoring observation
                </p>
              </div>

              <span
                className={`status-badge ${
                  latest.alert_status === 1
                    ? "high"
                    : "low"
                }`}
              >
                {latest.alert_status === 1
                  ? "ALERT"
                  : "NORMAL"}
              </span>
            </div>

            <div className="bird-details-grid">
              <div className="detail-box">
                <span>Camera</span>
                <strong>{latest.camera_id}</strong>
              </div>

              <div className="detail-box">
                <span>Health Class</span>
                <strong>
                  {latest.predicted_class}
                </strong>
              </div>

              <div className="detail-box">
                <span>Confidence</span>
                <strong>
                  {(latest.confidence * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="detail-box">
                <span>Uncertainty</span>
                <strong>
                  {(latest.uncertainty * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="detail-box">
                <span>Temporal Evidence</span>
                <strong>
                  {latest.temporal_evidence.toFixed(2)}
                </strong>
              </div>

              <div className="detail-box">
                <span>Alert Threshold</span>
                <strong>
                  {latest.alert_threshold.toFixed(1)}
                </strong>
              </div>

              <div className="detail-box">
                <span>Temperature</span>
                <strong>
                  {latest.temperature}°C
                </strong>
              </div>

              <div className="detail-box">
                <span>Humidity</span>
                <strong>
                  {latest.humidity}%
                </strong>
              </div>

              <div className="detail-box">
                <span>Ammonia</span>
                <strong>
                  {latest.ammonia}
                </strong>
              </div>

              <div className="detail-box">
                <span>Environment Risk</span>
                <strong>
                  {(latest.environment_risk * 100).toFixed(0)}%
                </strong>
              </div>
            </div>
          </section>

          <section className="bird-detail-card">
            <div className="card-header">
              <div>
                <h2>Detected Classes</h2>
                <p>
                  Health classes observed during this session
                </p>
              </div>
            </div>

            <div className="bird-details-grid">
              {classesDetected.map((className) => (
                <div className="detail-box" key={className}>
                  <span>Detected Class</span>
                  <strong>{className}</strong>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </>
  );
}

/* ---------------- Reusable Stat Card ---------------- */

function StatCard({ icon, label, value }) {
  return (
    <div className="stat-card">
      <div className="stat-icon">
        {icon}
      </div>

      <div>
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

export default App;