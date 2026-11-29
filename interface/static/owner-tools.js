// Small helpers shared by the owner-only parts of Settings (Character, Testing).
// Everything shown comes from the server or the model, so it is written with textContent.
import { readJsonResponse } from "/assets/lib/http.js";

export const $ = (id) => document.getElementById(id);

export function token() {
  try {
    return sessionStorage.getItem("openrook_owner_token") || sessionStorage.getItem("openrook_api_token") || "";
  } catch { return ""; }
}

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

export function notice(message, tone) {
  const toast = $("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.className = "toast" + (tone ? " " + tone : "");
  toast.hidden = false;
  setTimeout(() => { toast.hidden = true; }, 5200);
}

// One owner request. A refusal or failure throws with the server's own words.
export async function ownerRequest(url, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (token()) headers.Authorization = "Bearer " + token();
  if (options.body !== undefined && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  const res = await fetch(url, { ...options, headers });
  if (res.status === 401) {
    $("tokenBtn")?.click();
    throw new Error("Unauthorized. Set the owner token for this browser session.");
  }
  const data = await readJsonResponse(res);
  if (!res.ok) {
    const detail = data && data.detail;
    throw new Error(typeof detail === "string" ? detail : (detail ? JSON.stringify(detail) : "HTTP " + res.status));
  }
  return data;
}

export function guarded(action) {
  return (...args) => Promise.resolve().then(() => action(...args)).catch((error) => notice(error.message || String(error), "error"));
}

export function when(isoOrSeconds) {
  const date = typeof isoOrSeconds === "number" ? new Date(isoOrSeconds * 1000) : new Date(isoOrSeconds);
  return Number.isNaN(date.getTime()) ? String(isoOrSeconds || "") : date.toLocaleString();
}
