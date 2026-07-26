import { FormEvent, useState } from "react";
const API_BASE = "https://phishguard-ai-1j93.onrender.com";

type Mode = "url" | "email";
type ScanResult = {
  prediction: "safe" | "suspicious" | "phishing";
  risk_score: number;
  confidence: number;
  reasons: string[];
  ml_score?: number;
  heuristic_score?: number;
  threat_intel_score?: number;
};

const examples = [
  "https://example.com",
  "https://paypal-login-security.example.com/verify",
  "http://192.0.2.10/account/login",
];

export default function App() {
  const [mode, setMode] = useState<Mode>("url");
  const [url, setUrl] = useState("");
  const [email, setEmail] = useState("");
  const [subject, setSubject] = useState("");
  const [sender, setSender] = useState("");
  const [result, setResult] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function scan(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    const endpoint = mode === "url" ? "/api/v1/url/scan" : "/api/v1/email/scan";
    const body = mode === "url" ? { url } : { text: email, subject, sender };
    try {
      const response = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "The scan could not be completed.");
      setResult(data);
    } catch (scanError) {
      setError(scanError instanceof Error ? scanError.message : "The scan failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand"><span className="brand-mark">✦</span><span>PhishGuard <em>AI</em></span></div>
        <span className="status"><i /> Protection engine online</span>
      </header>
      <section className="hero">
        <p className="eyebrow">INTELLIGENT THREAT ANALYSIS</p>
        <h1>Know before you click.</h1>
        <p className="subtitle">Combine machine learning, URL intelligence, and explainable security signals in one fast scan.</p>
      </section>
      <section className="workspace">
        <div className="panel input-panel">
          <div className="tabs">
            <button className={mode === "url" ? "active" : ""} onClick={() => setMode("url")}>URL scan</button>
            <button className={mode === "email" ? "active" : ""} onClick={() => setMode("email")}>Email scan</button>
          </div>
          <form onSubmit={scan}>
            {mode === "url" ? <>
              <label htmlFor="url">Website address</label>
              <input id="url" value={url} onChange={(event) => setUrl(event.target.value)} placeholder="https://your-website.com" required />
              <div className="examples">{examples.map((example) => <button type="button" key={example} onClick={() => setUrl(example)}>{example}</button>)}</div>
            </> : <>
              <label htmlFor="sender">Sender <span>(optional)</span></label>
              <input id="sender" value={sender} onChange={(event) => setSender(event.target.value)} placeholder="security@example.com" />
              <label htmlFor="subject">Subject <span>(optional)</span></label>
              <input id="subject" value={subject} onChange={(event) => setSubject(event.target.value)} placeholder="Your account needs attention" />
              <label htmlFor="email">Email content</label>
              <textarea id="email" value={email} onChange={(event) => setEmail(event.target.value)} placeholder="Paste the email body here..." required />
            </>}
            <button className="scan-button" disabled={loading}>{loading ? "Analyzing..." : "Analyze with PhishGuard  →"}</button>
          </form>
          {error && <div className="error">{error}</div>}
        </div>
        <ResultCard result={result} loading={loading} />
      </section>
      <footer><span>PhishGuard AI</span><span>Local-first analysis · External lookups are optional</span><span>API · Docs</span></footer>
    </main>
  );
}

function ResultCard({ result, loading }: { result: ScanResult | null; loading: boolean }) {
  if (loading) return <div className="panel result-card empty"><div className="pulse" /><h2>Reading the signals</h2><p>Extracting features and checking the decision engine...</p></div>;
  if (!result) return <div className="panel result-card empty"><div className="empty-icon">◎</div><h2>Your result will appear here</h2><p>Submit a URL or email to see a risk score, confidence, and the evidence behind the decision.</p></div>;
  return <div className={`panel result-card ${result.prediction}`}>
    <div className="result-top"><div><p className="eyebrow">ANALYSIS COMPLETE</p><h2>{result.prediction === "safe" ? "Looks safe" : result.prediction === "suspicious" ? "Needs caution" : "High-risk detected"}</h2></div><div className="score"><strong>{result.risk_score}</strong><span>/100</span></div></div>
    <div className="meter"><span style={{ width: `${result.risk_score}%` }} /></div>
    <div className="stats"><div><span>Prediction</span><strong>{result.prediction}</strong></div><div><span>Confidence</span><strong>{Math.round(result.confidence * 100)}%</strong></div>{result.ml_score !== undefined && <div><span>ML signal</span><strong>{Math.round(result.ml_score * 100)}%</strong></div>}</div>
    <h3>Why this result?</h3><ul>{result.reasons.map((reason) => <li key={reason}><span>✓</span>{reason}</li>)}</ul>
  </div>;
}
