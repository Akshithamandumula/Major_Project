/* ── main.js – Recycle AI ── */

/* ════════════════════ Drag & Drop Upload ════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
  const zone = document.getElementById('uploadZone');
  const fileInput = document.getElementById('imageInput');
  const preview = document.getElementById('imgPreview');
  const previewWrap = document.getElementById('previewWrap');
  const uploadForm = document.getElementById('uploadForm');

  if (zone) {
    zone.addEventListener('click', () => fileInput.click());
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => {
      e.preventDefault();
      zone.classList.remove('dragover');
      const file = e.dataTransfer.files[0];
      if (file) { fileInput.files = e.dataTransfer.files; showPreview(file); }
    });
    fileInput && fileInput.addEventListener('change', () => {
      if (fileInput.files[0]) showPreview(fileInput.files[0]);
    });
  }

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = e => {
      if (preview) { preview.src = e.target.result; }
      if (previewWrap) previewWrap.classList.remove('d-none');
      if (zone) zone.classList.add('d-none');
    };
    reader.readAsDataURL(file);
  }

  /* ── Submit with animated modal ── */
  if (uploadForm) {
    uploadForm.addEventListener('submit', e => {
      if (!fileInput || !fileInput.files[0]) {
        e.preventDefault();
        alert('Please select an image first.');
        return;
      }
      showProcessingModal();
      /* let form submit normally – modal stays until redirect */
    });
  }
});

/* ════════════════════ Processing Modal ════════════════════ */
const STEPS = [
  { icon: 'bi-shield-check',       text: 'Validating Image',         sub: 'Checking format and integrity...' },
  { icon: 'bi-crop',               text: 'Image Preprocessing',      sub: 'Resizing to 224×224 pixels...' },
  { icon: 'bi-layers',             text: 'Dataset Split',             sub: 'Allocating train/val/test sets...' },
  { icon: 'bi-stars',              text: 'Data Augmentation',         sub: 'Applying flips, rotations, zoom...' },
  { icon: 'bi-diagram-3',          text: 'Feature Extraction',        sub: 'Extracting CNN deep features...' },
  { icon: 'bi-cpu',                text: 'Existing Model Prediction', sub: 'Running baseline CNN...' },
  { icon: 'bi-lightning-charge',   text: 'Proposed Model Prediction', sub: 'Running EfficientNet transfer model...' },
  { icon: 'bi-graph-up-arrow',     text: 'Probability Calculation',   sub: 'Softmax over 10 waste classes...' },
  { icon: 'bi-bar-chart-line',     text: 'Generating Graphs',         sub: 'Rendering accuracy & comparison charts...' },
  { icon: 'bi-check2-circle',      text: 'Finalising Result',         sub: 'Storing prediction & comparison...' },
];

function showProcessingModal() {
  /* Build modal HTML */
  const backdrop = document.createElement('div');
  backdrop.id = 'procModal';
  backdrop.style.cssText = `position:fixed;inset:0;background:rgba(30,0,20,.6);
    backdrop-filter:blur(4px);z-index:9999;display:flex;align-items:center;justify-content:center;`;

  const card = document.createElement('div');
  card.style.cssText = `background:#fff;border-radius:20px;padding:2rem;width:520px;
    max-width:95vw;max-height:90vh;overflow-y:auto;
    box-shadow:0 20px 60px rgba(233,30,140,.35);`;

  const title = `
    <div style="text-align:center;margin-bottom:1.5rem;">
      <div style="font-size:2rem;margin-bottom:.4rem;">♻️</div>
      <h5 style="font-weight:800;color:#c2185b;margin:0;">Processing Your Image</h5>
      <p style="font-size:.82rem;color:#9c7ba8;margin:.25rem 0 0;">AI analysis in progress — please wait…</p>
    </div>
    <div class="processing-progress mb-3"><div id="procBar" class="processing-progress-bar"></div></div>
  `;

  let stepsHtml = '<div id="procSteps">';
  STEPS.forEach((s, i) => {
    stepsHtml += `
      <div class="processing-step" id="step${i}">
        <div class="ps-icon"><i class="bi ${s.icon}"></i></div>
        <div>
          <div class="ps-text">${s.text}</div>
          <div class="ps-sub">${s.sub}</div>
        </div>
        <div class="ms-auto" id="stepStatus${i}" style="font-size:.85rem;font-weight:600;color:#ccc;">Waiting</div>
      </div>`;
  });
  stepsHtml += '</div>';

  card.innerHTML = title + stepsHtml;
  backdrop.appendChild(card);
  document.body.appendChild(backdrop);

  /* Animate steps */
  let current = 0;
  const delaysMs = [400, 600, 500, 700, 800, 900, 900, 600, 700, 500];

  function activateStep(idx) {
    if (idx >= STEPS.length) return;
    const el = document.getElementById(`step${idx}`);
    const st = document.getElementById(`stepStatus${idx}`);
    if (!el) return;
    el.classList.add('active');
    if (st) { st.textContent = 'Running…'; st.style.color = '#e91e8c'; }
    /* Update progress bar */
    const bar = document.getElementById('procBar');
    if (bar) bar.style.width = `${Math.round(((idx + 1) / STEPS.length) * 100)}%`;
    setTimeout(() => {
      el.classList.remove('active');
      el.classList.add('done');
      if (st) { st.textContent = '✓ Done'; st.style.color = '#28a745'; }
      const icon = el.querySelector('.ps-icon');
      if (icon) { icon.innerHTML = '<i class="bi bi-check-lg"></i>'; }
      activateStep(idx + 1);
    }, delaysMs[idx] || 600);
  }
  activateStep(0);
}

/* ════════════════════ Confidence Bar Animation ════════════════════ */
function animateBars() {
  document.querySelectorAll('.confidence-bar-fill').forEach(el => {
    const target = el.dataset.width || '0';
    setTimeout(() => { el.style.width = target + '%'; }, 200);
  });
}
document.addEventListener('DOMContentLoaded', animateBars);

/* ════════════════════ Chart Helper: default options ════════════════════ */
function pinkChartDefaults() {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { labels: { font: { family: 'Poppins', size: 12 }, color: '#4a2c5e' } },
      tooltip: {
        backgroundColor: '#fff',
        borderColor: '#f48fb1',
        borderWidth: 1,
        titleColor: '#c2185b',
        bodyColor: '#4a2c5e',
        titleFont: { weight: 'bold' },
      }
    },
    scales: {
      x: { grid: { color: 'rgba(233,30,140,.07)' }, ticks: { color: '#9c7ba8', font: { family: 'Poppins', size: 11 } } },
      y: { grid: { color: 'rgba(233,30,140,.07)' }, ticks: { color: '#9c7ba8', font: { family: 'Poppins', size: 11 } } },
    }
  };
}

const PINK1 = '#e91e8c', PINK2 = '#ff6b9d', PINK3 = '#ff85b3',
      BLUE1 = '#1565c0', TEAL1 = '#00897b', ORG1  = '#ef6c00',
      PRP1  = '#7b1fa2';

/* ════════════════════ Build Charts ════════════════════ */
function buildLineChart(ctxId, labels, datasets, yLabel) {
  const ctx = document.getElementById(ctxId);
  if (!ctx) return;
  const opts = pinkChartDefaults();
  if (opts.scales.y) opts.scales.y.title = { display: true, text: yLabel || '', color: '#9c7ba8' };
  new Chart(ctx, { type: 'line', data: { labels, datasets }, options: opts });
}

function buildBarChart(ctxId, labels, datasets, yLabel) {
  const ctx = document.getElementById(ctxId);
  if (!ctx) return;
  const opts = pinkChartDefaults();
  if (opts.scales.y) opts.scales.y.title = { display: true, text: yLabel || '', color: '#9c7ba8' };
  new Chart(ctx, { type: 'bar', data: { labels, datasets }, options: opts });
}

function buildRadarChart(ctxId, labels, datasets) {
  const ctx = document.getElementById(ctxId);
  if (!ctx) return;
  new Chart(ctx, {
    type: 'radar',
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { font: { family: 'Poppins', size: 12 }, color: '#4a2c5e' } } },
      scales: {
        r: {
          beginAtZero: false, min: 70, max: 100,
          grid: { color: 'rgba(233,30,140,.15)' },
          ticks: { color: '#9c7ba8', font: { size: 10 } },
          pointLabels: { font: { family: 'Poppins', size: 11 }, color: '#4a2c5e' }
        }
      }
    }
  });
}

/* ════════════════════ Confusion Matrix Heatmap ════════════════════ */
function buildConfusionMatrix(containerId, classes, matrix) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const n = classes.length;
  const colCount = n + 1;
  container.style.display = 'grid';
  container.style.gridTemplateColumns = `80px repeat(${n}, 1fr)`;
  container.style.gap = '2px';

  /* top-left empty */
  const empty = document.createElement('div');
  empty.textContent = 'Actual \\ Pred';
  empty.style.cssText = 'font-size:.6rem;color:#9c7ba8;display:flex;align-items:center;justify-content:center;text-align:center;padding:2px;font-weight:700;';
  container.appendChild(empty);

  /* header row */
  classes.forEach(cls => {
    const h = document.createElement('div');
    h.className = 'cm-header-cell';
    h.textContent = cls;
    container.appendChild(h);
  });

  /* data rows */
  matrix.forEach((row, ri) => {
    const rowLabel = document.createElement('div');
    rowLabel.className = 'cm-header-cell';
    rowLabel.textContent = classes[ri];
    container.appendChild(rowLabel);
    row.forEach((val, ci) => {
      const cell = document.createElement('div');
      cell.className = 'cm-cell';
      cell.textContent = val;
      const maxVal = 100, intensity = val / maxVal;
      if (ri === ci) {
        const r = Math.round(200 + 55 * intensity);
        const g = Math.round(50 - 30 * intensity);
        const b = Math.round(140 + 50 * intensity);
        cell.style.background = `rgb(${r},${g},${b})`;
        cell.style.color = '#fff';
      } else {
        const v = Math.round(255 - intensity * 120);
        cell.style.background = `rgb(${v}, ${Math.round(v * 0.85)}, ${Math.round(v * 0.92)})`;
        cell.style.color = intensity > 0.4 ? '#fff' : '#5a3d6e';
      }
      container.appendChild(cell);
    });
  });
}

/* ════════════════════ Dashboard Activity Charts ════════════════════ */
function initDashboardCharts(months, userCounts, predCounts) {
  buildLineChart('userActivityChart', months,
    [
      { label: 'New Users',    data: userCounts, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.1)', tension: .4, fill: true, pointBackgroundColor: PINK1 },
      { label: 'Predictions', data: predCounts, borderColor: BLUE1,  backgroundColor: 'rgba(21,101,192,.08)', tension: .4, fill: true, pointBackgroundColor: BLUE1 }
    ], 'Count');
}

/* ════════════════════ Report Charts ════════════════════ */
function initReportCharts(months, accTrend, predCounts, cpu, mem, reqs, perfLabels, perfE, perfP, classAcc, wasteClasses) {
  /* Analytics: accuracy trend */
  buildLineChart('analyticsAccChart', months,
    [{ label: 'System Accuracy (%)', data: accTrend, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.1)', tension: .4, fill: true, pointBackgroundColor: PINK1 }],
    'Accuracy (%)');

  /* Analytics: prediction counts */
  buildBarChart('analyticsPredChart', months,
    [{ label: 'Predictions', data: predCounts, backgroundColor: 'rgba(233,30,140,.7)', borderRadius: 8, borderSkipped: false }],
    'Count');

  /* System: CPU, Memory, Requests */
  buildLineChart('systemChart', months,
    [
      { label: 'CPU (%)',       data: cpu,  borderColor: PINK1, tension: .4, pointBackgroundColor: PINK1 },
      { label: 'Memory (%)',    data: mem,  borderColor: BLUE1, tension: .4, pointBackgroundColor: BLUE1 },
      { label: 'Requests',     data: reqs, borderColor: TEAL1, tension: .4, pointBackgroundColor: TEAL1 }
    ], 'Value');

  /* Performance comparison */
  buildBarChart('perfCompChart', perfLabels,
    [
      { label: 'Existing Model',  data: perfE, backgroundColor: 'rgba(21,101,192,.75)',  borderRadius: 8 },
      { label: 'Proposed Model',  data: perfP, backgroundColor: 'rgba(233,30,140,.75)', borderRadius: 8 }
    ], 'Score (%)');

  /* Class-wise accuracy */
  buildBarChart('classAccChart', wasteClasses,
    [{ label: 'Accuracy (%)', data: classAcc, backgroundColor: wasteClasses.map((_,i) => `hsl(${320+i*12},80%,55%)`), borderRadius: 8 }],
    'Accuracy (%)');
}

/* ════════════════════ Evaluation Charts ════════════════════ */
function initEvalCharts(epochsE, taccE, vaccE, tlosE, vlosE,
                        epochsP, taccP, vaccP, tlosP, vlosP,
                        perfE, perfP, cmClasses, cmMatrix,
                        classNames, classCounts, cwAcc, wasteClasses) {
  /* Existing – accuracy */
  buildLineChart('eAccChart', epochsE,
    [
      { label: 'Train Acc (%)', data: taccE, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.08)', tension: .3, fill: true },
      { label: 'Val Acc (%)',   data: vaccE, borderColor: BLUE1, backgroundColor: 'rgba(21,101,192,.06)', tension: .3, fill: true }
    ], 'Accuracy (%)');

  /* Existing – loss */
  buildLineChart('eLossChart', epochsE,
    [
      { label: 'Train Loss', data: tlosE, borderColor: ORG1, tension: .3, pointRadius: 1 },
      { label: 'Val Loss',   data: vlosE, borderColor: PRP1, tension: .3, pointRadius: 1 }
    ], 'Loss');

  /* Proposed – accuracy */
  buildLineChart('pAccChart', epochsP,
    [
      { label: 'Train Acc (%)', data: taccP, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.08)', tension: .3, fill: true },
      { label: 'Val Acc (%)',   data: vaccP, borderColor: TEAL1, backgroundColor: 'rgba(0,137,123,.06)', tension: .3, fill: true }
    ], 'Accuracy (%)');

  /* Proposed – loss */
  buildLineChart('pLossChart', epochsP,
    [
      { label: 'Train Loss', data: tlosP, borderColor: ORG1, tension: .3, pointRadius: 1 },
      { label: 'Val Loss',   data: vlosP, borderColor: PRP1, tension: .3, pointRadius: 1 }
    ], 'Loss');

  /* Existing vs Proposed – bar */
  const metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
  buildBarChart('compareBarChart', metrics,
    [
      { label: 'Existing',  data: perfE, backgroundColor: 'rgba(21,101,192,.75)',  borderRadius: 8 },
      { label: 'Proposed',  data: perfP, backgroundColor: 'rgba(233,30,140,.75)', borderRadius: 8 }
    ], 'Score (%)');

  /* Radar */
  buildRadarChart('radarChart', metrics,
    [
      { label: 'Existing', data: perfE, borderColor: BLUE1,  backgroundColor: 'rgba(21,101,192,.18)', pointBackgroundColor: BLUE1 },
      { label: 'Proposed', data: perfP, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.15)', pointBackgroundColor: PINK1 }
    ]);

  /* Confusion Matrix */
  buildConfusionMatrix('cmContainer', cmClasses, cmMatrix);

  /* Class distribution */
  buildBarChart('distChart', classNames,
    [{ label: 'Images', data: classCounts, backgroundColor: classNames.map((_,i) => `hsl(${320+i*15},75%,58%)`), borderRadius: 8 }],
    'Image Count');

  /* Class-wise accuracy */
  buildBarChart('cwAccChart', wasteClasses,
    [{ label: 'Accuracy (%)', data: cwAcc, backgroundColor: 'rgba(233,30,140,.72)', borderRadius: 8, borderSkipped: false }],
    'Accuracy (%)');
}

/* ════════════════════ Result Page Charts ════════════════════ */
function initResultCharts(epochs, taccE, vaccE, tlosE, vlosE,
                          taccP, vaccP, tlosP, vlosP,
                          perfE, perfP, cmClasses, cmMatrix,
                          classNames, classCounts, cwAcc, wasteClasses) {
  /* 1. Train Acc vs Val Acc – Existing */
  buildLineChart('r_eAccChart', epochs, [
    { label: 'Existing Train Acc', data: taccE, borderColor: BLUE1, tension: .3, pointRadius: 0 },
    { label: 'Existing Val Acc',   data: vaccE, borderColor: PINK1, tension: .3, pointRadius: 0 }
  ], 'Accuracy (%)');

  /* 2. Train Loss vs Val Loss – Existing */
  buildLineChart('r_eLossChart', epochs, [
    { label: 'Existing Train Loss', data: tlosE, borderColor: ORG1, tension: .3, pointRadius: 0 },
    { label: 'Existing Val Loss',   data: vlosE, borderColor: PRP1, tension: .3, pointRadius: 0 }
  ], 'Loss');

  /* 3. Proposed Accuracy */
  buildLineChart('r_pAccChart', epochs, [
    { label: 'Proposed Train Acc', data: taccP, borderColor: TEAL1, tension: .3, pointRadius: 0 },
    { label: 'Proposed Val Acc',   data: vaccP, borderColor: PINK1, tension: .3, pointRadius: 0 }
  ], 'Accuracy (%)');

  /* 4. Proposed Loss */
  buildLineChart('r_pLossChart', epochs, [
    { label: 'Proposed Train Loss', data: tlosP, borderColor: ORG1, tension: .3, pointRadius: 0 },
    { label: 'Proposed Val Loss',   data: vlosP, borderColor: PRP1, tension: .3, pointRadius: 0 }
  ], 'Loss');

  /* 5. Existing vs Proposed Accuracy */
  const metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score'];
  buildBarChart('r_compareChart', metrics, [
    { label: 'Existing', data: perfE, backgroundColor: 'rgba(21,101,192,.75)',  borderRadius: 8 },
    { label: 'Proposed', data: perfP, backgroundColor: 'rgba(233,30,140,.75)', borderRadius: 8 }
  ], 'Score (%)');

  /* 6. Precision comparison */
  buildBarChart('r_precisionChart', ['Existing', 'Proposed'], [
    { label: 'Precision (%)', data: [perfE[1], perfP[1]], backgroundColor: [BLUE1, PINK1], borderRadius: 8 }
  ], 'Precision (%)');

  /* 7. Recall comparison */
  buildBarChart('r_recallChart', ['Existing', 'Proposed'], [
    { label: 'Recall (%)', data: [perfE[2], perfP[2]], backgroundColor: [BLUE1, PINK1], borderRadius: 8 }
  ], 'Recall (%)');

  /* 8. F1-Score comparison */
  buildBarChart('r_f1Chart', ['Existing', 'Proposed'], [
    { label: 'F1-Score (%)', data: [perfE[3], perfP[3]], backgroundColor: [TEAL1, ORG1], borderRadius: 8 }
  ], 'F1-Score (%)');

  /* 9. Confusion Matrix */
  buildConfusionMatrix('r_cmContainer', cmClasses, cmMatrix);

  /* 10. Class Distribution */
  buildBarChart('r_distChart', classNames, [
    { label: 'Images', data: classCounts, backgroundColor: classNames.map((_,i) => `hsl(${320+i*15},75%,58%)`), borderRadius: 8 }
  ], 'Image Count');

  /* 11. Class-Wise Accuracy */
  buildBarChart('r_cwAccChart', wasteClasses, [
    { label: 'Accuracy (%)', data: cwAcc, backgroundColor: 'rgba(233,30,140,.72)', borderRadius: 8 }
  ], 'Accuracy (%)');

  /* 12. Model Performance Radar */
  buildRadarChart('r_radarChart', metrics, [
    { label: 'Existing', data: perfE, borderColor: BLUE1,  backgroundColor: 'rgba(21,101,192,.18)', pointBackgroundColor: BLUE1 },
    { label: 'Proposed', data: perfP, borderColor: PINK1, backgroundColor: 'rgba(233,30,140,.15)', pointBackgroundColor: PINK1 }
  ]);
}
