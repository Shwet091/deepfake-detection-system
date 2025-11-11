import React, { useEffect, useMemo, useState } from "react";
import { Player } from "@lottiefiles/react-lottie-player";

const API_BASE = "http://127.0.0.1:8000";

export default function ChatbotPanel() {
  // faqs: [{key, question, answer}]
  const [faqs, setFaqs] = useState([]);
  const [selectedKey, setSelectedKey] = useState("");
  const [answer, setAnswer] = useState("");
  const [visible, setVisible] = useState(true);

  useEffect(() => {
    (async () => {
      try {
        const r = await fetch(`${API_BASE}/chatbot/faqs`);
        const data = await r.json();
        const list = Array.isArray(data?.faqs) ? data.faqs : [];
        setFaqs(list);
        if (list.length) setSelectedKey(list[0].key);
      } catch {
        setFaqs([]);
      }
    })();
  }, []);

  const faqMap = useMemo(() => {
    const m = {};
    faqs.forEach(f => { m[f.key] = f; });
    return m;
  }, [faqs]);

  const ask = () => {
    const item = faqMap[selectedKey];
    setAnswer(item?.answer || "Sorry, I couldn't find the answer.");
  };

  if (!visible) {
    return (
      <div style={{ ...wrap, width: 56, right: 16 }}>
        <button
          onClick={() => setVisible(true)}
          style={{
            width: 56,
            height: 56,
            borderRadius: 28,
            border: 'none',
            background: '#3b82f6',
            color: '#fff',
            cursor: 'pointer',
            boxShadow: '0 8px 18px rgba(0,0,0,.3)',
            fontSize: 22,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
          }}
          aria-label="Open assistant"
        >
          {/* emoji makes the small button look friendlier */}
          <span role="img" aria-label="robot">🤖</span>
        </button>
      </div>
    );
  }

  return (
    <div style={wrap}>
      {/* Single hero above the chatbot */}
      <div style={lottieBox}>
        <Player
          src="/animations/chatbot-hero.json"
          autoplay
          loop
          keepLastFrame
          controls={false}
          style={{ width: "100%", height: "100%", objectFit: "contain" }}
        />
      </div>

      {/* Chat card (dropdown only) */}
      <div style={{ ...card, position: 'relative' }}>
        <div style={{ fontWeight: 800, marginBottom: 10 }}>Assistant</div>

        {/* close button (top-right of the card) */}
        <button
          onClick={() => setVisible(false)}
          style={{
            position: 'absolute',
            top: 8,
            right: 8,
            background: 'transparent',
            border: '1px solid rgba(255,255,255,.08)',
            color: '#e8eef9',
            padding: '4px 8px',
            borderRadius: 8,
            cursor: 'pointer',
            fontWeight: 700,
          }}
        >
          Close
        </button>

        <div style={{ display: "flex", gap: 8, marginBottom: 10 }}>
          <select
            value={selectedKey}
            onChange={(e) => setSelectedKey(e.target.value)}
            style={select}
          >
            {faqs.map(f => (
              <option key={f.key} value={f.key}>{f.question}</option>
            ))}
          </select>
          <button onClick={ask} style={btn}>Ask</button>
        </div>

        <div style={answerBox}>
          {answer || "Pick a question and press Ask."}
        </div>
      </div>
    </div>
  );
}

/* ---- styles ---- */
const wrap = {
  position: "fixed",
  right: 24,
  top: "60%",                  // slightly lower than center
  transform: "translateY(-50%)",
  width: 240,                  // more compact
  zIndex: 4,
  pointerEvents: "auto",
};

const lottieBox = {
  width: "100%",
  height: 160,
  marginBottom: 10,
  filter: "drop-shadow(0 8px 24px rgba(0,0,0,.35))",
  borderRadius: 16,
  overflow: "hidden",
  border: "1px solid rgba(255,255,255,.08)",
  background: "rgba(255,255,255,.04)",
};

const card = {
  background: "rgba(18,33,66,.92)",
  border: "1px solid rgba(255,255,255,.08)",
  borderRadius: 16,
  padding: 12,
  color: "#e8eef9",
  boxShadow: "0 18px 36px rgba(0,0,0,.35)",
};

const select = {
  flex: 1,
  background: "rgba(255,255,255,.08)",
  color: "#e8eef9",
  border: "1px solid rgba(255,255,255,.12)",
  padding: "8px 10px",
  borderRadius: 10,
  minWidth: 0,
};

const btn = {
  background: "#3b82f6",
  color: "#fff",
  border: "none",
  padding: "8px 12px",
  borderRadius: 10,
  fontWeight: 600,
  cursor: "pointer",
};

const answerBox = {
  minHeight: 80,
  background: "rgba(255,255,255,.04)",
  border: "1px solid rgba(255,255,255,.08)",
  borderRadius: 10,
  padding: 10,
  whiteSpace: "pre-wrap",
};
