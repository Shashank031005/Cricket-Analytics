import { useEffect, useState } from 'react'
import { get } from '../services/api.js'

export default function useApi(path) {
  const [state, setState] = useState({ path: null, data: null, error: null, loading: Boolean(path) })
  useEffect(() => {
    if (!path) return undefined
    let live = true
    setState({ path, data: null, error: null, loading: true })
    get(path)
      .then((data) => live && setState({ path, data, error: null, loading: false }))
      .catch((error) => live && setState({ path, data: null, error, loading: false }))
    return () => {
      live = false
    }
  }, [path])
  if (!path) return { data: null, error: null, loading: false }
  if (state.path !== path) return { data: null, error: null, loading: true }
  return state
}
