import React from 'react'
import { artifactUrl } from '../services/api'
import ConfusionMatrix from '../components/ConfusionMatrix'

export default function EvaluationPage({ metrics, loading, error }) {
  if (loading) {
    return (
      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
        <span className="spinner" /> Loading model evaluation metrics...
      </div>
    )
  }

  if (error) {
    return <div className="alert-error">Failed to load evaluation metrics: {error}</div>
  }

  if (!metrics || !metrics.loaded) {
    return (
      <div className="card">
        <p style={{ color: 'var(--text-muted)' }}>
          Model metrics are not available yet. Run <code>python backend/ml/train.py</code> and{' '}
          <code>python backend/ml/evaluate.py</code> first.
        </p>
      </div>
    )
  }

  const tm = metrics.test_metrics || {}
  const comparison = metrics.model_comparison || []
  const overfit = metrics.overfitting_check || {}
  const plots = metrics.plots || []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="grid-4">
        <div className="card">
          <div className="stat-label">Test Accuracy</div>
          <div className="stat-value">{(tm.accuracy * 100).toFixed(2)}%</div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Champion: {metrics.best_model_name}</div>
        </div>
        <div className="card">
          <div className="stat-label">Macro Precision</div>
          <div className="stat-value" style={{ color: '#a78bfa' }}>{(tm.precision_macro * 100).toFixed(2)}%</div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Weighted: {(tm.precision_weighted * 100).toFixed(2)}%</div>
        </div>
        <div className="card">
          <div className="stat-label">Macro Recall</div>
          <div className="stat-value" style={{ color: 'var(--warning)' }}>{(tm.recall_macro * 100).toFixed(2)}%</div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Weighted: {(tm.recall_weighted * 100).toFixed(2)}%</div>
        </div>
        <div className="card">
          <div className="stat-label">ROC-AUC (OvR)</div>
          <div className="stat-value" style={{ color: 'var(--accent)' }}>{(tm.roc_auc_ovr * 100).toFixed(2)}%</div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Macro F1: {(tm.f1_macro * 100).toFixed(2)}%</div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Model Benchmark Comparison (Base Paper Baseline vs. Proposed Models)</span>
          <span className="badge badge-low">Stratified Held-Out Test Split</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Role</th>
                <th>Accuracy (%)</th>
                <th>Precision (%)</th>
                <th>Recall (%)</th>
                <th>F1-Score (%)</th>
                <th>ROC-AUC (%)</th>
                <th>Params (M)</th>
              </tr>
            </thead>
            <tbody>
              {comparison.map((row) => (
                <tr
                  key={row.model_name}
                  style={{
                    background: row.is_best ? 'rgba(56, 189, 248, 0.08)' : 'transparent',
                    fontWeight: row.is_best ? 600 : 400,
                  }}
                >
                  <td>
                    {row.display_name}{' '}
                    {row.is_best && <span className="badge badge-low">Best</span>}
                  </td>
                  <td style={{ color: 'var(--text-muted)' }}>{row.role}</td>
                  <td style={{ color: row.is_best ? 'var(--primary)' : 'inherit' }}>
                    {(row.accuracy * 100).toFixed(2)}%
                  </td>
                  <td>{(row.precision_macro * 100).toFixed(2)}%</td>
                  <td>{(row.recall_macro * 100).toFixed(2)}%</td>
                  <td>{(row.f1_macro * 100).toFixed(2)}%</td>
                  <td>{(row.roc_auc_ovr * 100).toFixed(2)}%</td>
                  <td>{row.params_m}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Test Confusion Matrix</span>
          </div>
          <ConfusionMatrix matrix={metrics.confusion_matrix} classNames={metrics.class_names} />
        </div>

        <div className="card">
          <div className="card-title">
            <span>Honest Overfitting &amp; Generalization Audit</span>
            <span className={`badge ${overfit.status === 'Healthy' ? 'badge-low' : 'badge-medium'}`}>
              {overfit.status || 'Checked'}
            </span>
          </div>
          <p style={{ fontSize: '0.92rem', color: 'var(--text-muted)', marginBottom: '0.85rem' }}>
            {overfit.verdict}
          </p>
          <div className="grid-3">
            <div style={{ background: 'var(--bg-elevated)', padding: '0.75rem', borderRadius: '8px' }}>
              <div className="stat-label">Train Acc</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>
                {overfit.train_accuracy ? `${(overfit.train_accuracy * 100).toFixed(2)}%` : '—'}
              </div>
            </div>
            <div style={{ background: 'var(--bg-elevated)', padding: '0.75rem', borderRadius: '8px' }}>
              <div className="stat-label">Val Acc</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>
                {overfit.val_accuracy ? `${(overfit.val_accuracy * 100).toFixed(2)}%` : '—'}
              </div>
            </div>
            <div style={{ background: 'var(--bg-elevated)', padding: '0.75rem', borderRadius: '8px' }}>
              <div className="stat-label">Train-Test Gap</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--accent)' }}>
                {overfit.train_test_gap !== undefined ? `${(overfit.train_test_gap * 100).toFixed(2)}%` : '—'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {plots.length > 0 && (
        <div className="card">
          <div className="card-title">
            <span>Generated Evaluation, Training &amp; Explainability Plots</span>
          </div>
          <div className="grid-2">
            {plots.map((p) => (
              <div key={p.filename} style={{ background: 'var(--bg-elevated)', padding: '0.85rem', borderRadius: '10px' }}>
                <div style={{ fontWeight: 600, marginBottom: '0.5rem', fontSize: '0.9rem' }}>{p.title}</div>
                <img
                  src={artifactUrl(p.filename)}
                  alt={p.title}
                  style={{ width: '100%', borderRadius: '8px', background: '#fff' }}
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
