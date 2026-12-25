/**
 * API client helpers for the Karachi Real Estate Price Prediction Flask backend.
 * Reads base URL from VITE_API_URL (default: http://localhost:5000).
 */

const API_BASE_URL = (
  import.meta.env.VITE_API_URL ??
  (import.meta.env.DEV ? "http://localhost:5000" : "")
).replace(/\/+$/, "");

async function requestJson(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  let response;

  try {
    response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch {
    throw new Error(
      "Prices could not be loaded right now. Please try again later."
    );
  }

  let data;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      (data && data.error) ||
      `Request failed with status ${response.status}.`;
    throw new Error(message);
  }

  return data;
}

/** GET /api/locations -> sorted array of Karachi location names */
export function fetchLocations() {
  return requestJson("/api/locations");
}

/** GET /api/stats -> real dataset statistics & model metrics from meta.json */
export function fetchStats() {
  return requestJson("/api/stats");
}

/** GET /api/featured -> 3 random real listings from cleaned data */
export function fetchFeatured(propertyType = "") {
  const query = propertyType ? `?type=${encodeURIComponent(propertyType)}` : "";
  return requestJson(`/api/featured${query}`);
}

/** POST /api/predict -> two-stage price prediction + K-Means market segment */
export function predictProperty(payload) {
  return requestJson("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** GET /api/matches -> real listings close to the searched property */
export function fetchMatches({ location, property_type, bedrooms, area_sqft }) {
  const query = new URLSearchParams({
    location,
    type: property_type,
    bedrooms,
    area_sqft,
  });
  return requestJson(`/api/matches?${query}`);
}

export { API_BASE_URL };
