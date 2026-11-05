// Static concept interactions. No production API calls or financial calculations.
(() => {
  const toast = document.createElement('div');
  toast.className = 'prototype-toast';
  toast.setAttribute('role', 'status');
  document.body.append(toast);
  const apiStatus = document.querySelector('.top-status');
  if (apiStatus) apiStatus.innerHTML = '<i></i> API status preview';
  let toastTimer;
  function showToast(message) {
    toast.textContent = message;
    toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('show'), 3500);
  }

  // The overview visualizes coverage cells—not a fictitious financial time series.
  const signal = document.querySelector('.signal');
  const signalPlot = signal?.querySelector('.signal-plot');
  if (signalPlot) signalPlot.setAttribute('aria-hidden', 'true');
  const grid = document.createElement('div');
  grid.className = 'coverage-beats';
  grid.setAttribute('aria-label', 'Illustrative coverage matrix for three companies and three fiscal years');
  grid.innerHTML = `
    <span></span><span class="year">FY 2023</span><span class="year">FY 2024</span><span class="year">FY 2025</span>
    <span class="co">Airbus</span><button class="cell" data-detail="Airbus FY2023: 10 validated facts from a comparative period; no standalone indexed PDF."><strong>10</strong><small>comparative</small></button><button class="cell" data-detail="Airbus FY2024: 23 validated facts and an indexed PDF."><strong>23</strong><small>facts + PDF</small></button><button class="cell" data-detail="Airbus FY2025: 13 validated facts and an indexed PDF."><strong>13</strong><small>facts + PDF</small></button>
    <span class="co">Safran</span><button class="cell empty" data-detail="No Safran FY2023 coverage is represented in this concept."><strong>—</strong><small>not covered</small></button><button class="cell" data-detail="Safran FY2024: 12 validated facts from comparative figures; no standalone indexed PDF."><strong>12</strong><small>comparative</small></button><button class="cell" data-detail="Safran FY2025: 12 validated facts and an indexed PDF."><strong>12</strong><small>facts + PDF</small></button>
    <span class="co">VINCI</span><button class="cell empty" data-detail="No VINCI FY2023 coverage is represented in this concept."><strong>—</strong><small>not covered</small></button><button class="cell partial" data-detail="VINCI FY2024: 3 validated facts from comparative figures. Financial coverage is partial."><strong>03</strong><small>partial</small></button><button class="cell partial" data-detail="VINCI FY2025: 3 validated facts and an indexed PDF. Financial coverage is partial."><strong>03</strong><small>partial</small></button>`;
  signal?.querySelector('.signal-body')?.append(grid);
  const inspector = document.createElement('div');
  inspector.className = 'signal-inspector';
  inspector.setAttribute('role', 'status');
  signal?.append(inspector);
  let inspectorTimer;
  grid.querySelectorAll('.cell').forEach(cell => cell.addEventListener('click', () => {
    inspector.textContent = cell.dataset.detail;
    inspector.classList.add('visible');
    clearTimeout(inspectorTimer);
    inspectorTimer = setTimeout(() => inspector.classList.remove('visible'), 4200);
  }));
  const legend = signal?.querySelector('.signal-legend');
  if (legend) legend.innerHTML = '<span><i class="legend-line"></i>Verified facts</span><span><i class="legend-line blue"></i>Indexed PDF</span><em>Cell counts show coverage, not metric completeness.</em>';

  // Prototype chart modes demonstrate richer visualization grammar, never live figures.
  const chartBody = document.querySelector('#analysis .chart-body');
  const chartSvg = chartBody?.querySelector('.line-chart');
  if (chartBody && chartSvg) {
    chartBody.insertAdjacentHTML('afterbegin', '<div class="chart-switcher" aria-label="Illustrative chart mode"><button class="active" data-chart="revenue">Revenue</button><button data-chart="margin">Margin</button><button data-chart="cash">Cash flow</button></div>');
    const chartTitle = document.querySelector('#analysis .analysis-charts .surface-head h2');
    const chartDescriptions = {
      revenue: ['Revenue trajectory', 'Illustrative revenue trend; actual values require compatible validated facts.'],
      margin: ['Margin movement', 'Percentage-point comparisons would use Python-calculated, compatible margins.'],
      cash: ['Cash generation', 'Cash-flow comparisons require matching scope, period, and units.']
    };
    chartBody.querySelectorAll('[data-chart]').forEach(button => button.addEventListener('click', () => {
      chartBody.querySelectorAll('[data-chart]').forEach(item => item.classList.toggle('active', item === button));
      const [title, description] = chartDescriptions[button.dataset.chart];
      if (chartTitle) chartTitle.textContent = title;
      const note = document.querySelector('#analysis .chart-note');
      if (note) note.textContent = `${description} The shapes in this mockup are visual examples, not Airbus or Safran financial data.`;
      chartSvg.style.filter = button.dataset.chart === 'margin' ? 'hue-rotate(17deg)' : button.dataset.chart === 'cash' ? 'hue-rotate(-24deg)' : 'none';
    }));
  }
  const divergence = document.querySelector('#analysis .divergence');
  if (divergence) {
    divergence.querySelectorAll('.divergence-row').forEach(row => row.remove());
    divergence.querySelector('p').textContent = 'A measurement-quality panel belongs beside every comparison.';
    divergence.querySelector('.evidence')?.insertAdjacentText('beforebegin', '');
    divergence.querySelector('.evidence')?.insertAdjacentHTML('beforebegin', '<div class="data-state-grid"><span><strong>Revenue</strong>Comparable</span><span><strong>Profit</strong>Basis review</span><span><strong>Cash flow</strong>Source check</span></div>');
    divergence.querySelector('.evidence').textContent = 'If a measure is unavailable or non-comparable, show why. Never plot zero in its place.';
  }
  const analysisToolbar = document.querySelector('#analysis .toolbar');
  analysisToolbar?.insertAdjacentHTML('afterend', '<div class="analysis-view-tabs" role="tablist" aria-label="Analysis sections"><button class="active" type="button">Overview</button><button type="button">Statements</button><button type="button">Ratios</button><button type="button">Sources & validation</button></div>');
  document.querySelectorAll('.analysis-view-tabs button').forEach(button => button.addEventListener('click', () => {
    document.querySelectorAll('.analysis-view-tabs button').forEach(item => item.classList.toggle('active',item===button));
    showToast('This is a visual concept. The live Analysis page retains all four sections.');
  }));

  // Evidence and tool steps respond visibly to the analyst's action.
  const steps = document.querySelector('.analysis-steps');
  if (steps) {
    steps.setAttribute('role', 'button');
    steps.setAttribute('tabindex', '0');
    steps.setAttribute('aria-expanded', 'false');
    steps.insertAdjacentHTML('afterend', '<div class="step-details"><div class="step"><b>01</b> Retrieve validated measures · success</div><div class="step"><b>02</b> Explore statement context · success</div><div class="step"><b>03</b> Compare compatible periods · qualified</div><div class="fine">Illustrative tool trace. The production UI would show actual executed tools only.</div></div>');
    function toggleSteps() {
      const open = steps.getAttribute('aria-expanded') !== 'true';
      steps.setAttribute('aria-expanded', String(open));
      steps.nextElementSibling.classList.toggle('open', open);
    }
    steps.addEventListener('click', toggleSteps);
    steps.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggleSteps(); } });
  }
  document.querySelectorAll('.cite').forEach(citation => {
    citation.setAttribute('tabindex','0');
    citation.setAttribute('role','button');
    function focusCitation() {
      const id = citation.textContent.trim();
      const source = [...document.querySelectorAll('.source-card')].find(card => card.textContent.includes(id));
      document.querySelectorAll('.source-card').forEach(card => card.classList.toggle('highlighted', card === source));
      source?.scrollIntoView({behavior:'smooth',block:'nearest'});
    }
    citation.addEventListener('click',focusCitation);
    citation.addEventListener('keydown',event => { if (event.key === 'Enter') focusCitation(); });
  });
  const composer = document.querySelector('.composer');
  if (composer) composer.firstChild.replaceWith(Object.assign(document.createElement('input'), {type:'text',placeholder:'Ask a follow-up about the evidence or reporting year',ariaLabel:'Example question (mockup only)'}));
  composer?.querySelector('button')?.addEventListener('click', () => showToast('Visual prototype only — no question was sent.'));

  const reportForm = document.querySelector('.report-form');
  reportForm?.querySelector('.button')?.insertAdjacentHTML('beforebegin','<div class="readiness-preview"><strong>Data readiness preview</strong><span>Validated rows and comparable years appear here before report generation. Unavailable data stays visible as a limitation.</span></div>');
  reportForm?.querySelector('.button')?.addEventListener('click', () => showToast('Visual prototype only — no report job was created.'));
  document.querySelector('#reports .job:nth-of-type(2)')?.insertAdjacentHTML('beforeend','<div class="progress" aria-label="Illustrative job progress"><i></i></div>');

  const companies = document.querySelector('#companies .data-list');
  companies?.insertAdjacentHTML('beforebegin','<div class="catalog-summary"><span><strong>03</strong> companies</span><span><strong>04</strong> indexed reports</span><span>Financial coverage differs by period.</span></div><div class="catalog-toolbar"><button class="chip soft">All companies</button><button class="chip">Indexed documents</button><button class="chip">Validated periods</button></div>');
  const documents = document.querySelector('#documents .data-list');
  documents?.insertAdjacentHTML('afterend','<div class="document-guidance"><div><b>Upload and index</b>PDF processing creates searchable passages.</div><div><b>Run Analysis</b>Validated financial knowledge is a separate step.</div><div><b>Inspect source</b>Open original reports at cited pages.</div></div>');

  document.querySelectorAll('#analysis .view-heading .button,#documents .view-heading .button,#assistant .view-heading .button').forEach(button => button.addEventListener('click', () => showToast('Visual prototype only — the live workflow is unchanged.')));
  document.querySelectorAll('.chip:not([data-chart]),.catalog-toolbar .chip').forEach(button => button.addEventListener('click', () => showToast('Visual selector only — no production setting changed.')));
})();
