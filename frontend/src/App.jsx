import React, { useMemo, useRef, useState } from "react";
import { Player } from "@lottiefiles/react-lottie-player";
import ChatbotPanel from "./Chatbot.jsx";

/* -------- Small UI bits -------- */
const Toggle = ({ checked, onChange, label, disabled = false }) => (
  <label className="switch" style={{ gap: 8, opacity: disabled ? 0.6 : 1 }}>
    <input
      type="checkbox"
      checked={checked}
      onChange={(e) => onChange(e.target.checked)}
      disabled={disabled}
    />
    <span>{label}</span>
  </label>
);

const prettyPct = (x) => `${(x * 100).toFixed(2)}%`;

/* -------- API -------- */
const API_BASE = "http://127.0.0.1:8000";
async function postForm(url, formData) {
  const r = await fetch(url, { method: "POST", body: formData });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export default function App() {
  const fileRef = useRef(null);

  /* Prediction state */
  const [file, setFile] = useState(null);
  const [model, setModel] = useState("ensemble"); // 'resnet50' | 'vit' | 'ensemble'
  const [useFaceCrop, setUseFaceCrop] = useState(true);
  const [fallbackCenter, setFallbackCenter] = useState(true);
  const [loading, setLoading] = useState(false);

  /* Ensemble weights */
  const [wResNet, setWResNet] = useState(0.55);
  const [wViT, setWViT] = useState(0.45);
  const norm = useMemo(() => {
    const s = Math.max(wResNet + wViT, 1e-6);
    return { rn: wResNet / s, vt: wViT / s };
  }, [wResNet, wViT]);

  /* Results */
  const [result, setResult] = useState(null);
  const [previewOrig, setPreviewOrig] = useState(null);
  const [previewProc, setPreviewProc] = useState(null);
  const [error, setError] = useState("");

  const Progress = () => (
    <div
      style={{
        width: "100%",
        height: 6,
        background: "rgba(255,255,255,.12)",
        borderRadius: 6,
        overflow: "hidden",
        marginTop: 12,
      }}
    >
      <div
        className="bar"
        style={{
          width: loading ? "100%" : "0%",
          height: "100%",
          background: "#3b82f6",
          transition: "width 1.2s ease",
        }}
      />
    </div>
  );

  const onAnalyze = async () => {
    setError("");
    setResult(null);
    setPreviewProc(null);
    if (!file) {
      setError("Please select an image first.");
      return;
    }
    setLoading(true);
    try {
      const f = new FormData();
      f.append("file", file);
      f.append("face_focus", String(useFaceCrop));
      f.append("fallback_center", String(fallbackCenter));

      let url = `${API_BASE}/predict`;
      if (model === "resnet50" || model === "vit") {
        f.append("model", model);
      } else {
        url = `${API_BASE}/predict_ensemble`;
        f.append("w_resnet", String(wResNet));
        f.append("w_vit", String(wViT));
      }

      const data = await postForm(url, f);
      setResult(data);
      if (data.processed_image_b64) setPreviewProc(data.processed_image_b64);
      setPreviewOrig(URL.createObjectURL(file));
    } catch (e) {
      console.error(e);
      setError("Prediction failed. Check backend logs.");
    } finally {
      setLoading(false);
    }
  };

  /* ---- styles ---- */
  const labelBadge = {
    padding: "6px 12px",
    background: "rgba(255,255,255,.06)",
    border: "1px solid rgba(255,255,255,.07)",
    borderRadius: 10,
    fontSize: 12,
  };

  // ONE background lottie on each side (kept visually outside the card so they don't
  // overlap the chatbot panel). width and offset tuned to match the screenshot.
  const lottieBG = {
    position: "fixed",
    top: "14vh",
    width: 320,
    opacity: 0.28,
    pointerEvents: "none",
    zIndex: 1,
    filter: "drop-shadow(0 8px 24px rgba(0,0,0,.35))",
  };

  // Narrow, centered main card to match screenshot: fixed sensible max and responsive
  // behavior. Use min() so on small screens it remains usable.
  const mainWrap = {
    // make the card a bit smaller for a tighter, centered layout
    maxWidth: 640,
    width: "min(620px, 92vw)",
    margin: "0 auto", // horizontally centered
    position: "relative",
    zIndex: 2,
  };

  return (
    // center the main card vertically and horizontally
    <div style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", padding: "3vh 3vw" }}>
      {/* Left background removed to avoid partial/half illustration on the left edge */}
      {/* Background Lotties removed to keep edges clean; page uses gradient background only */}

      {/* -------- Centered MAIN CARD (narrow) -------- */}
      <div style={mainWrap} className="card">
        <h1>🎭 Deepfake Detection System</h1>
        <div className="subtitle">AI-powered media authenticity checker</div>

        <div className="panel">
          <div className="row">
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
                setResult(null);
                setError("");
                setPreviewProc(null);
                setPreviewOrig(e.target.files?.[0] ? URL.createObjectURL(e.target.files[0]) : null);
              }}
            />

            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="vit">Vision Transformer</option>
              <option value="resnet50">ResNet-50</option>
              <option value="ensemble">Ensemble (ResNet + ViT)</option>
            </select>

            <button className="btn" onClick={onAnalyze} disabled={loading || !file}>
              {loading ? "Analyzing…" : "Analyze"}
            </button>
          </div>

          {model === "ensemble" && (
            <div style={{ marginTop: 18 }}>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                    <strong>ResNet weight</strong>
                    <span>{Math.round(wResNet * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={wResNet}
                    onChange={(e) => setWResNet(parseFloat(e.target.value))}
                    style={{ width: "100%" }}
                  />
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                    <strong>ViT weight</strong>
                    <span>{Math.round(wViT * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={wViT}
                    onChange={(e) => setWViT(parseFloat(e.target.value))}
                    style={{ width: "100%" }}
                  />
                </div>
              </div>
              <div style={{ marginTop: 8, fontSize: 12, opacity: 0.8 }}>
                Weights are normalized on the server. Current:&nbsp;
                <span className="chip" style={labelBadge}>ResNet={norm.rn.toFixed(2)}</span>&nbsp;
                <span className="chip" style={labelBadge}>ViT={norm.vt.toFixed(2)}</span>
              </div>
            </div>
          )}

          <div style={{ marginTop: 14, display: "flex", gap: 16, flexDirection: "column" }}>
            <Toggle
              checked={useFaceCrop}
              onChange={setUseFaceCrop}
              label="Face-focus + 224×224 (match training extractor)"
            />
            <Toggle
              checked={fallbackCenter}
              onChange={setFallbackCenter}
              label="Fallback to center crop if no face"
              disabled={!useFaceCrop}
            />
          </div>

          {loading && <div className="topbar" />}
          {loading && <Progress />}
          {!!error && <div style={{ marginTop: 12, color: "#ffb4b4" }}>{error}</div>}
        </div>

        <div className="panel" style={{ borderBottom: "none" }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 18 }}>
            <div>
              <div className="chip" style={{ ...labelBadge, marginBottom: 8 }}>Original</div>
              <div style={{ width: 320, maxWidth: "100%" }}>
                {previewOrig ? (
                  <img
                    src={previewOrig}
                    alt="original"
                    className="preview"
                    style={{ width: "100%", height: "auto", borderRadius: 12 }}
                  />
                ) : (
                  <div className="panel" style={{ height: 224, display: "grid", placeItems: "center" }}>
                    No image
                  </div>
                )}
              </div>
            </div>

            <div>
              <div className="chip" style={{ ...labelBadge, marginBottom: 8 }}>Processed (224×224)</div>
              <div style={{ width: 320, maxWidth: "100%" }}>
                {previewProc ? (
                  <img
                    src={previewProc}
                    alt="processed"
                    className="preview"
                    style={{ width: "100%", height: "auto", borderRadius: 12 }}
                  />
                ) : (
                  <div className="panel" style={{ height: 224, display: "grid", placeItems: "center" }}>—</div>
                )}
              </div>
            </div>
          </div>

          {result && (
            <div style={{ marginTop: 18 }}>
              <div className="result-label" style={{ fontSize: 22, fontWeight: 800 }}>
                {result.label}
              </div>
              <div style={{ marginTop: 8 }}>
                Confidence: <strong>{prettyPct(result.confidence)}</strong>
              </div>
              <div style={{ marginTop: 6 }}>
                Model:&nbsp;<span className="chip" style={labelBadge}>{result.model}</span>
              </div>
              {result.details && (
                <div style={{ marginTop: 8, fontSize: 13, opacity: 0.85 }}>
                  {typeof result.details.p_real_resnet === "number" && (
                    <span className="chip" style={{ ...labelBadge, marginRight: 6 }}>
                      p_real_resnet={result.details.p_real_resnet.toFixed(3)}
                    </span>
                  )}
                  {typeof result.details.p_real_vit === "number" && (
                    <span className="chip" style={{ ...labelBadge, marginRight: 6 }}>
                      p_real_vit={result.details.p_real_vit.toFixed(3)}
                    </span>
                  )}
                  {typeof result.details.p_real_ens === "number" && (
                    <span className="chip" style={labelBadge}>
                      p_real_ens={result.details.p_real_ens.toFixed(3)}
                    </span>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        <footer style={{ padding: 16, textAlign: "center", opacity: 0.6, fontSize: 12 }}>
          © 2025 Deepfake AI Research | Prototype Frontend
        </footer>
      </div>

      {/* Right-middle Chatbot (compact) */}
      <ChatbotPanel />
    </div>
  );
}
