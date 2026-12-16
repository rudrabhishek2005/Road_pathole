import React, { useRef, useState } from 'react'
import { predictBase64, predictImageFile } from '../services/api'
import ConfidenceChart from '../components/ConfidenceChart'

export default function PredictPage() {
  const [mode, setMode] = useState('upload') // 'upload' | 'camera'
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [latitude, setLatitude] = useState('13.6288')
  const [longitude, setLongitude] = useState('79.4192')
  const [locationName, setLocationName] = useState('NH-71 Tirupati Corridor')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [cameraActive, setCameraActive] = useState(false)

  const fileInputRef = useRef(null)
  const videoRef = useRef(null)
  const streamRef = useRef(null)

  const handleFilePick = (file) => {
    if (!file) return
    setError('')
    setResult(null)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  const startCamera = async () => {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      setCameraActive(true)
    } catch (err) {
      setError(`Camera access unavailable: ${err.message}`)
    }
  }

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraActive(false)
  }

  const captureAndPredict = async () => {
    if (!videoRef.current) return
    const canvas = document.createElement('canvas')
    canvas.width = videoRef.current.videoWidth || 640
    canvas.height = videoRef.current.videoHeight || 480
    const ctx = canvas.getContext('2d')
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.9)
    setPreviewUrl(dataUrl)

    setLoading(true)
    setError('')
    try {
      const data = await predictBase64(dataUrl, { latitude, longitude, locationName })
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleUploadSubmit = async (e) => {
    e.preventDefault()
    if (!selectedFile) {
      setError('Please select or drop a road surface image first.')
      return
    }
    setLoading(true)
    setError('')
    try {
      const data = await predictImageFile(selectedFile, { latitude, longitude, locationName })
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const severityBadge = (tier) => {
    const t = (tier || '').toLowerCase()
    if (t === 'critical') return 'badge-critical'
    if (t === 'high') return 'badge-high'
    if (t === 'medium') return 'badge-medium'
    return 'badge-low'
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="card">
        <div className="card-title">
          <span>Road Surface Damage Inspection</span>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button
              type="button"
              className={`btn ${mode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => {
                stopCamera()
                setMode('upload')
              }}
            >
              Image Upload
            </button>
            <button
              type="button"
              className={`btn ${mode === 'camera' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setMode('camera')}
            >
              Live Camera
            </button>
          </div>
        </div>

        {error && <div className="alert-error">{error}</div>}

        <div className="grid-2">
          <div>
            {mode === 'upload' ? (
              <form onSubmit={handleUploadSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <div
                  className={`dropzone ${dragOver ? 'dragover' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault()
                    setDragOver(true)
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault()
                    setDragOver(false)
                    handleFilePick(e.dataTransfer.files?.[0])
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    style={{ display: 'none' }}
                    onChange={(e) => handleFilePick(e.target.files?.[0])}
                  />
                  <p style={{ fontWeight: 600, marginBottom: '0.35rem' }}>
                    {selectedFile ? selectedFile.name : 'Click or Drag & Drop Road Image'}
                  </p>
                  <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                    Supports JPG, PNG, BMP, WEBP up to 16 MB
                  </p>
                </div>

                <div className="grid-3">
                  <div>
                    <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Corridor / Location</label>
                    <input
                      className="input"
                      value={locationName}
                      onChange={(e) => setLocationName(e.target.value)}
                      placeholder="Road segment name"
                    />
                  </div>
                  <div>
                    <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Latitude</label>
                    <input
                      className="input"
                      value={latitude}
                      onChange={(e) => setLatitude(e.target.value)}
                      placeholder="13.6288"
                    />
                  </div>
                  <div>
                    <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Longitude</label>
                    <input
                      className="input"
                      value={longitude}
                      onChange={(e) => setLongitude(e.target.value)}
                      placeholder="79.4192"
                    />
                  </div>
                </div>

                <button type="submit" className="btn btn-primary" disabled={loading || !selectedFile}>
                  {loading ? (
                    <>
                      <span className="spinner" /> Analyzing Pavement...
                    </>
                  ) : (
                    'Detect Road Damage & Priority'
                  )}
                </button>
              </form>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{
                    width: '100%',
                    maxHeight: '280px',
                    background: '#050914',
                    borderRadius: '10px',
                    border: '1px solid var(--border)',
                  }}
                />
                <div style={{ display: 'flex', gap: '0.75rem' }}>
                  {!cameraActive ? (
                    <button type="button" className="btn btn-primary" onClick={startCamera}>
                      Start Live Camera
                    </button>
                  ) : (
                    <>
                      <button type="button" className="btn btn-primary" onClick={captureAndPredict} disabled={loading}>
                        {loading ? 'Analyzing Frame...' : 'Capture & Predict'}
                      </button>
                      <button type="button" className="btn btn-secondary" onClick={stopCamera}>
                        Stop Camera
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', fontWeight: 600 }}>
              {result?.detections_overlay
                ? `Detected Defects (${result.total_detections ?? 0} found) & Grad-CAM Localization`
                : 'Input Preview & Grad-CAM Localization'}
            </div>
            <div className="grid-2">
              <div style={{ background: '#091020', borderRadius: '10px', padding: '0.5rem', textAlign: 'center', minHeight: '200px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                {result?.detections_overlay ? (
                  <img src={result.detections_overlay} alt="All detected road defects" style={{ maxWidth: '100%', maxHeight: '250px', borderRadius: '8px' }} />
                ) : previewUrl ? (
                  <img src={previewUrl} alt="Road preview" style={{ maxWidth: '100%', maxHeight: '250px', borderRadius: '8px' }} />
                ) : (
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>No image selected</span>
                )}
              </div>
              <div style={{ background: '#091020', borderRadius: '10px', padding: '0.5rem', textAlign: 'center', minHeight: '200px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                {result?.explainability?.gradcam_overlay ? (
                  <img
                    src={result.explainability.gradcam_overlay}
                    alt="Grad-CAM Overlay"
                    style={{ maxWidth: '100%', maxHeight: '250px', borderRadius: '8px' }}
                  />
                ) : (
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>Grad-CAM heatmap will appear here</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {result && (
        <>
          <div className="grid-2">
            <div className="card">
              <div className="card-title">
                <span>Diagnosis &amp; Maintenance Priority</span>
                <span className={`badge ${severityBadge(result.priority?.severity_tier)}`}>
                  {result.priority?.severity_tier} Priority
                </span>
              </div>

              <div className="grid-2" style={{ marginBottom: '1rem' }}>
                <div style={{ background: 'var(--bg-elevated)', padding: '0.9rem', borderRadius: '10px' }}>
                  <div className="stat-label">Primary Damage</div>
                  <div style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--primary)', marginTop: '0.25rem' }}>
                    {result.predicted_class.replace(/_/g, ' ')}
                  </div>
                  <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                    Confidence: <strong>{(result.confidence * 100).toFixed(2)}%</strong> &bull; Total Detected:{' '}
                    <strong>{result.total_detections ?? 0}</strong>
                  </div>
                </div>
                <div style={{ background: 'var(--bg-elevated)', padding: '0.9rem', borderRadius: '10px' }}>
                  <div className="stat-label">Priority Score</div>
                  <div style={{ fontSize: '1.35rem', fontWeight: 700, color: 'var(--warning)', marginTop: '0.25rem' }}>
                    {result.priority?.priority_score} / 100
                  </div>
                  <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                    SLA: <strong>{result.priority?.recommended_sla}</strong>
                  </div>
                </div>
              </div>

              <p style={{ fontSize: '0.9rem', marginBottom: '0.85rem' }}>
                <strong>Engineering Action:</strong> {result.priority?.action}
              </p>

              <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                <span>DaPE Orientation: <strong>{result.explainability?.dape_dominant_angle_deg}&deg;</strong></span>
                <span>Edge Density: <strong>{result.explainability?.dape_edge_density}</strong></span>
                <span>Defect Area Ratio: <strong>{(result.explainability?.damage_extent_ratio * 100).toFixed(1)}%</strong></span>
                <span>Latency: <strong>{result.inference_time_ms} ms</strong></span>
              </div>
            </div>

            <div className="card">
              <div className="card-title">
                <span>Class Probability Distribution</span>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{result.model_name}</span>
              </div>
              <ConfidenceChart predictions={result.top_predictions} />
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>All Detected Road Defects ({result.total_detections ?? 0})</span>
              <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                {Object.entries(result.class_counts || {}).map(([cls, count]) => (
                  <span key={cls} className="badge badge-medium">
                    {cls.replace(/_/g, ' ')}: {count}
                  </span>
                ))}
              </div>
            </div>

            {result.detections && result.detections.length > 0 ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Defect Type</th>
                      <th>Confidence</th>
                      <th>Bounding Box (x1, y1, x2, y2)</th>
                      <th>Area Coverage</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.detections.map((d) => (
                      <tr key={d.id}>
                        <td><strong>#{d.id}</strong></td>
                        <td style={{ fontWeight: 600 }}>{d.label.replace(/_/g, ' ')}</td>
                        <td style={{ color: 'var(--accent)', fontWeight: 600 }}>{(d.confidence * 100).toFixed(1)}%</td>
                        <td><code>[{d.bbox.join(', ')}]</code></td>
                        <td>{(d.area_ratio * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                No localized bounding boxes exceeded the confidence threshold; see full-image classification and Grad-CAM above.
              </p>
            )}
          </div>
        </>
      )}
    </div>
  )
}
