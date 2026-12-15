import React, { useEffect, useState } from 'react'
import { getInspections } from '../services/api'
import GisMapPanel from '../components/GisMapPanel'

export default function HomePage({ metrics, health, setPage }) {
  const [inspections, setInspections] = useState([])
  const testMetrics = metrics?.test_metrics || {}
  const accPct = testMetrics.accuracy ? `${(testMetrics.accuracy * 100).toFixed(2)}%` : '—'
  const f1Pct = testMetrics.f1_macro ? `${(testMetrics.f1_macro * 100).toFixed(2)}%` : '—'
  const rocPct = testMetrics.roc_auc_ovr ? `${(testMetrics.roc_auc_ovr * 100).toFixed(2)}%` : '—'

  useEffect(() => {
    getInspections()
      .then((d) => setInspections(d.inspections || []))
      .catch(() => {})
  }, [])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <section className="card" style={{ padding: '2rem', background: 'linear-gradient(135deg, #162238 0%, #101b30 100%)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1.25rem', alignItems: 'center' }}>
          <div style={{ maxWidth: '720px' }}>
            <span className="badge badge-medium" style={{ marginBottom: '0.65rem' }}>
              WACV 2026 RoadBench Extension &bull; DaPE + DySnake + CBAM
            </span>
            <h1 style={{ fontSize: '2rem', lineHeight: 1.2, marginBottom: '0.75rem' }}>
              Intelligent Road Damage Detection &amp; Maintenance Prioritisation
            </h1>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.98rem' }}>
              Automated multi-class pavement distress recognition combining{' '}
              <strong>Disease-aware Positional Encoding (DaPE)</strong>,{' '}
              <strong>BiFPN multi-scale fusion</strong>, <strong>DySnake anisotropic crack kernels</strong>, and{' '}
              <strong>CBAM spatial-channel attention</strong> with Grad-CAM explainability and GIS maintenance priority scoring.
            </p>
            <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1.25rem', flexWrap: 'wrap' }}>
              <button className="btn btn-primary" onClick={() => setPage('predict')}>
                Launch Road Inspector
              </button>
              <button className="btn btn-secondary" onClick={() => setPage('evaluation')}>
                View Model Benchmarks
              </button>
            </div>
          </div>

          <div className="card" style={{ minWidth: '240px', background: 'rgba(11, 17, 32, 0.6)' }}>
            <div className="stat-label">Active Production Model</div>
            <div style={{ fontSize: '1.1rem', fontWeight: 700, margin: '0.35rem 0', color: 'var(--accent)' }}>
              {health?.model_name || metrics?.best_model_name || 'RoadVisionPlus'}
            </div>
            <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              Device: <strong>{health?.device || 'cpu/cuda'}</strong> &bull; Classes:{' '}
              <strong>{health?.num_classes || metrics?.class_names?.length || '—'}</strong>
            </div>
          </div>
        </div>
      </section>

      <section className="grid-4">
        <div className="card">
          <div className="stat-label">Test Accuracy</div>
          <div className="stat-value">{accPct}</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Target &gt; 90.0%</div>
        </div>
        <div className="card">
          <div className="stat-label">Macro F1-Score</div>
          <div className="stat-value" style={{ color: '#a78bfa' }}>{f1Pct}</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Class-balanced F1</div>
        </div>
        <div className="card">
          <div className="stat-label">ROC-AUC (OvR)</div>
          <div className="stat-value" style={{ color: 'var(--accent)' }}>{rocPct}</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>Multi-class discrimination</div>
        </div>
        <div className="card">
          <div className="stat-label">Base Paper Gap Closed</div>
          <div className="stat-value" style={{ color: 'var(--warning)' }}>78.6% &rarr; {accPct}</div>
          <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>vs. RoadCLIP (WACV 2026)</div>
        </div>
      </section>

      <section className="card">
        <div className="card-title">
          <span>GIS Maintenance Prioritisation Log</span>
          <button className="btn btn-secondary" onClick={() => setPage('predict')}>
            + New Inspection
          </button>
        </div>
        <GisMapPanel inspections={inspections} />
      </section>
    </div>
  )
}
