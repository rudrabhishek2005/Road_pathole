import React from 'react'

export default function ConfidenceChart({ predictions }) {
  if (!predictions || predictions.length === 0) return null

  return (
    <div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
        {predictions.map((item, idx) => {
          const pct = Math.round(item.probability * 1000) / 10
          const isTop = idx === 0
          return (
            <div key={item.label}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.88rem',
                  marginBottom: '0.25rem',
                }}
              >
                <span style={{ fontWeight: isTop ? 700 : 400, color: isTop ? 'var(--primary)' : 'var(--text)' }}>
                  {item.label.replace(/_/g, ' ')}
                </span>
                <span style={{ fontWeight: 600 }}>{pct.toFixed(1)}%</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.max(2, pct)}%`,
                    background: isTop
                      ? 'linear-gradient(90deg, #38bdf8, #22c55e)'
                      : 'linear-gradient(90deg, #475569, #64748b)',
                  }}
                />
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
