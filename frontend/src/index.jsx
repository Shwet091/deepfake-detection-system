import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";

// No React.StrictMode to prevent double-mount (which can duplicate animations)
createRoot(document.getElementById("root")).render(<App />);
