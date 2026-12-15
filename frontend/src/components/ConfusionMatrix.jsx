import React from 'react'

export default function ConfusionMatrix({ matrix, classNames }) {
  if (!matrix || matrix.length === 0 || !classNames || classNames.length === 0) {
    return <p style={{ color: 'var(--text-muted)' }}>Confusion matrix will appear after model evaluation.</p>
  }

  const maxVal = Math.max(1, ...matrix.flat())

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Actual \ Predicted</th>
            {classNames.map((name) => (
              <th key={name}>{name.replace(/_/g, ' ')}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => (
            <tr key={classNames[rIdx] || rIdx}>
              <td style={{ fontWeight: 600, color: 'var(--text-muted)' }}>
                {(classNames[rIdx] || `C${rIdx}`).replace(/_/g, ' ')}
              </td>
              {row.map((val, cIdx) => {
                const intensity = val / maxVal
                const isDiag = rIdx === cIdx
                const bg = isDiag
                  ? `rgba(34, 197, 94, ${0.15 + intensity * 0.55})`
                  : val > 0
                  ? `rgba(239, 68, 68, ${0.12 + intensity * 0.45})`
                  : 'transparent'
                return (
                  <td
                    key={cIdx}
                    style={{
                      background: bg,
                      textAlign: 'center',
                      fontWeight: isDiag ? 700 : 400,
                      borderRadius: '4px',
                    }}
                  >
                    {val}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
