import React from 'react'

export default function AboutPage() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      <div className="card">
        <h2 style={{ marginBottom: '0.5rem' }}>About RoadVision AI &amp; Base Paper Foundation</h2>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.94rem' }}>
          Built for <strong>Road Damage Detection &amp; Maintenance Prioritisation</strong> (Department of CSE - AI &amp; ML,
          Mohan Babu University, Tirupati), extending the WACV 2026 foundation paper{' '}
          <em>&ldquo;RoadBench: A Vision-Language Foundation Model and Benchmark for Road Damage Understanding&rdquo;</em>{' '}
          by Xi Xiao et al.
        </p>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ marginBottom: '0.6rem' }}>Research Innovation</h3>
          <ul style={{ paddingLeft: '1.2rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
            <li>
              <strong>Base Paper Baseline (RoadCLIP-DaPE):</strong> ViT-B/16 with Sobel structure-tensor Disease-aware
              Positional Encoding (<code>DaPE</code>) and learnable category prototypes.
            </li>
            <li>
              <strong>Proposed Architecture (RoadVisionPlus):</strong> Multi-scale BiFPN feature fusion, DySnake-inspired
              anisotropic crack strip convolutions (1&times;7, 7&times;1), CBAM spatial-channel attention, and DaPE
              orientation MLP fused with cosine prototype alignment.
            </li>
            <li>
              <strong>Operational GIS Pipeline:</strong> Converts visual predictions and Grad-CAM defect extent into a
              0&ndash;100 Maintenance Priority Score with engineering repair recommendations.
            </li>
          </ul>
        </div>

        <div className="card">
          <h3 style={{ marginBottom: '0.6rem' }}>Project Team (Batch-15, 4th Year AIML B-1)</h3>
          <ul style={{ paddingLeft: '1.2rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <li>Chakrala Nikitha &mdash; 23102A010076</li>
            <li>Pasam Mounish Srivastav Sai &mdash; 23102A010001</li>
            <li>Chava Sai Prasad &mdash; 23102A010050</li>
            <li>Mittapalli Anusree &mdash; 23102A010053</li>
          </ul>
          <p style={{ marginTop: '0.75rem', fontSize: '0.86rem', color: 'var(--text-muted)' }}>
            Project Guide: <strong>Mr. B. Raveendra Naick</strong> &bull; Section In-Charge: <strong>Dr. V. Bapuji</strong>
          </p>
        </div>
      </div>
    </div>
  )
}
