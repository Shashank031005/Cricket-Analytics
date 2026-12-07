const BASE = '/api'

async function request(path, options) {
  const res = await fetch(BASE + path, options)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = body.detail
    const message = detail && detail.errors ? detail.errors.join('; ') : typeof detail === 'string' ? detail : `Request failed (${res.status})`
    const err = new Error(message)
    err.status = res.status
    throw err
  }
  return body
}

export const get = (path) => request(path)
export const post = (path, payload) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
