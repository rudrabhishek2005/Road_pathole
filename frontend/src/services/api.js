const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

export function artifactUrl(filename) {
  return `${API_BASE}/api/metrics/artifacts/${encodeURIComponent(filename)}`
}

async function handleResponse(res) {
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.error || `Request failed with status ${res.status}`)
  }
  return data
}

export async function getHealth() {
  const res = await fetch(`${API_BASE}/api/health`)
  return handleResponse(res)
}

export async function getMetrics() {
  const res = await fetch(`${API_BASE}/api/metrics`)
  return handleResponse(res)
}

export async function getInspections() {
  const res = await fetch(`${API_BASE}/api/inspections`)
  return handleResponse(res)
}

export async function predictImageFile(file, { latitude, longitude, locationName } = {}) {
  const form = new FormData()
  form.append('file', file)
  if (latitude !== undefined && latitude !== '') form.append('latitude', latitude)
  if (longitude !== undefined && longitude !== '') form.append('longitude', longitude)
  if (locationName) form.append('location_name', locationName)

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: 'POST',
    body: form,
  })
  return handleResponse(res)
}

export async function predictBase64(imageBase64, { latitude, longitude, locationName } = {}) {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      image_base64: imageBase64,
      latitude,
      longitude,
      location_name: locationName,
    }),
  })
  return handleResponse(res)
}

export async function loginUser(email, password) {
  const res = await fetch(`${API_BASE}/api/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  })
  return handleResponse(res)
}

export async function registerUser(name, email, password) {
  const res = await fetch(`${API_BASE}/api/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password }),
  })
  return handleResponse(res)
}
