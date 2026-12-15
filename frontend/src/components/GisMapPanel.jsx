import React from 'react'

function tierClass(tier) {
  const t = (tier || '').toLowerCase()
  if (t === 'critical') return 'badge-critical'
  if (t === 'high') return 'badge-high'
  if (t === 'medium') return 'badge-medium'
  return 'badge-low'
}

export default function GisMapPanel({ inspections }) {
  if (!inspections || inspections.length === 0) {
    return (
      <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
        No GIS inspection logs yet. Run a prediction to record road segment GPS &amp; priority score.
      </p>
    )
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Corridor / Location</th>
            <th>GPS (Lat, Lng)</th>
            <th>Detected Defect</th>
            <th>Confidence</th>
            <th>Priority Score</th>
            <th>Severity &amp; SLA</th>
          </tr>
        </thead>
        <tbody>
          {inspections.map((item) => (
            <tr key={item.id + item.timestamp}>
              <td><code>{item.id}</code></td>
              <td>{item.location_name}</td>
              <td>{Number(item.latitude).toFixed(4)}, {Number(item.longitude).toFixed(4)}</td>
              <td style={{ fontWeight: 600 }}>{String(item.predicted_class).replace(/_/g, ' ')}</td>
              <td>{(Number(item.confidence) * 100).toFixed(1)}%</td>
              <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{item.priority_score} / 100</td>
              <td>
                <span className={`badge ${tierClass(item.severity_tier)}`}>
                  {item.severity_tier} ({item.recommended_sla})
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
