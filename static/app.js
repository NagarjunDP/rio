const PAGE_META = {
  overview: {
    title: 'DIGITAL SAFETY COMMAND CENTER',
    subtitle: 'Monitor digital conversations. Detect harmful behaviour. Protect students.',
  },
  live: {
    title: 'LIVE DIGITAL MONITORING',
    subtitle: 'Observe incoming digital conversations and detect potentially harmful interactions.',
  },
  analyze: {
    title: 'AI MESSAGE INTELLIGENCE',
    subtitle: 'Analyze digital conversations and identify potential cyberbullying.',
  },
  group: {
    title: 'GROUP SAFETY MONITOR',
    subtitle: 'Simulated WhatsApp classroom group monitoring powered by real-time ML detection.',
  },
  incidents: {
    title: 'INCIDENT & MODERATION CENTER',
    subtitle: 'Review flagged interactions, record teacher notes, and manage moderation actions.',
  },
  analytics: {
    title: 'ANALYTICS & REPORTS',
    subtitle: 'Interactive safety trends, platform comparisons, and exportable incident reports.',
  },
  model: {
    title: 'MODEL INTELLIGENCE',
    subtitle: 'XGBoost + TF-IDF architecture, dataset statistics, and verified evaluation metrics.',
  },
};

const charts = {};
let allIncidents = [];
let currentIncidentFilter = 'All Incidents';

// Live Monitoring State
let liveState = {
  status: 'STOPPED', // RUNNING | PAUSED | STOPPED
  timer: null,
  index: 0,
  processed: 0,
  threats: 0,
  safe: 0,
};

// Group Safety State
let groupState = {
  running: false,
  timer: null,
  index: 0,
  script: [],
  scanned: 0,
  flagged: 0,
  safe: 0,
  categories: {},
};

// Helper: Escape HTML
function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function riskPill(risk) {
  const cls = {
    Critical: 'pill-critical',
    High: 'pill-high',
    Medium: 'pill-medium',
    Low: 'pill-low',
  }[risk] || 'pill-medium';
  return `<span class="pill ${cls}">${esc(risk)}</span>`;
}

function statusPill(status) {
  const cls = {
    New: 'pill-new',
    'Under Review': 'pill-review',
    Confirmed: 'pill-confirmed',
    'False Positive': 'pill-false',
    Resolved: 'pill-resolved',
  }[status] || 'pill-new';
  return `<span class="pill ${cls}">${esc(status)}</span>`;
}

function renderChart(id, config) {
  if (charts[id]) charts[id].destroy();
  const ctx = document.getElementById(id);
  if (!ctx) return;
  charts[id] = new Chart(ctx, config);
}

Chart.defaults.color = '#94A3B8';
Chart.defaults.borderColor = 'rgba(148, 163, 184, 0.1)';
Chart.defaults.font.family = 'Inter, sans-serif';

// Navigation
function switchPage(page) {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.page === page);
  });
  document.querySelectorAll('.page-view').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `page-${page}`);
  });
  const meta = PAGE_META[page] || PAGE_META.overview;
  document.getElementById('topbarTitle').textContent = meta.title;
  document.getElementById('topbarSubtitle').textContent = meta.subtitle;

  if (page === 'overview') loadOverview();
  if (page === 'incidents') loadIncidents();
  if (page === 'analytics') loadAnalytics();
  if (page === 'model') loadModelIntelligence();
}

// 01. OVERVIEW
async function loadOverview() {
  const res = await fetch('/api/overview');
  const data = await res.json();

  document.getElementById('kpiAnalyzed').textContent = data.metrics.messages_analyzed.toLocaleString();
  document.getElementById('kpiFlagged').textContent = data.metrics.bullying_detected.toLocaleString();
  document.getElementById('kpiPending').textContent = data.metrics.pending_reviews;
  document.getElementById('kpiResolved').textContent = data.metrics.resolved_incidents.toLocaleString();
  document.getElementById('pendingBadge').textContent = data.metrics.pending_reviews;
  document.getElementById('notifCount').textContent = data.metrics.pending_reviews;

  // Activity Line Chart
  renderChart('overviewActivityChart', {
    type: 'line',
    data: {
      labels: data.activity_series.labels,
      datasets: [
        {
          label: 'Messages Scanned',
          data: data.activity_series.scanned,
          borderColor: '#477BFF',
          backgroundColor: 'rgba(71, 123, 255, 0.12)',
          fill: true,
          tension: 0.35,
          yAxisID: 'y',
        },
        {
          label: 'Bullying Detected',
          data: data.activity_series.detected,
          borderColor: '#EF4444',
          backgroundColor: 'rgba(239, 68, 68, 0.12)',
          fill: true,
          tension: 0.35,
          yAxisID: 'y1',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } },
      scales: {
        y: { type: 'linear', position: 'left', grid: { color: 'rgba(148,163,184,0.08)' } },
        y1: { type: 'linear', position: 'right', grid: { drawOnChartArea: false } },
      },
    },
  });

  // Threat Distribution Donut
  const distLabels = Object.keys(data.threat_distribution);
  const distVals = Object.values(data.threat_distribution);
  renderChart('overviewDonutChart', {
    type: 'doughnut',
    data: {
      labels: distLabels,
      datasets: [{
        data: distVals,
        backgroundColor: ['#477BFF', '#8865FF', '#EC4899', '#F59E0B', '#EF4444', '#10B981'],
        borderWidth: 0,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '64%',
      plugins: { legend: { position: 'right', labels: { boxWidth: 11, padding: 12 } } },
    },
  });

  // Recent Incidents Table
  const tbody = document.getElementById('overviewIncidentsBody');
  tbody.innerHTML = data.recent_incidents.map((inc) => `
    <tr>
      <td class="mono-id">${esc(inc.id)}</td>
      <td>${esc(inc.platform)}</td>
      <td class="msg-preview" title="${esc(inc.message)}">${esc(inc.message)}</td>
      <td>${esc(inc.short_category)}</td>
      <td>${riskPill(inc.risk)}</td>
      <td>${inc.confidence}%</td>
      <td>${statusPill(inc.status)}</td>
      <td><button class="btn-secondary-sm" onclick="openIncidentById('${esc(inc.id)}')">Review</button></td>
    </tr>
  `).join('');

  // Monitoring Channels
  const channelIcons = {
    'WhatsApp Groups': 'message-circle',
    'Instagram': 'instagram',
    'X / Twitter': 'at-sign',
    'Discord': 'gamepad-2',
    'Online Communities': 'globe',
  };
  const channelsGrid = document.getElementById('channelsGrid');
  channelsGrid.innerHTML = data.channels.map((ch) => `
    <div class="channel-card">
      <div class="channel-top">
        <div class="channel-name">${esc(ch.name)}</div>
        <i data-lucide="${channelIcons[ch.name] || 'shield'}" style="width:17px;height:17px;color:#477BFF;"></i>
      </div>
      <span class="badge-demo">${esc(ch.status)}</span>
      <div class="channel-metrics">
        <div>Analyzed<strong>${ch.analyzed.toLocaleString()}</strong></div>
        <div>Flagged<strong class="text-red">${ch.flagged.toLocaleString()}</strong></div>
      </div>
      <button class="btn-secondary-sm" onclick="switchPage('${ch.name === 'WhatsApp Groups' ? 'group' : 'live'}')">
        Open Monitor
      </button>
    </div>
  `).join('');
  lucide.createIcons();
}

// 02. LIVE MONITORING
function updateLiveButtons() {
  const pill = document.getElementById('liveStatusPill');
  const dot = document.getElementById('sidebarLiveDot');
  pill.textContent = liveState.status;
  pill.className = `status-pill ${liveState.status === 'RUNNING' ? 'running' : liveState.status === 'PAUSED' ? 'paused' : 'idle'}`;
  dot.classList.toggle('running', liveState.status === 'RUNNING');

  document.getElementById('btnLiveStart').disabled = liveState.status === 'RUNNING';
  document.getElementById('btnLivePause').disabled = liveState.status !== 'RUNNING';
  document.getElementById('btnLiveResume').disabled = liveState.status !== 'PAUSED';
  document.getElementById('btnLiveStop').disabled = liveState.status === 'STOPPED';
}

async function fetchLiveMessage() {
  const res = await fetch(`/api/live/next?index=${liveState.index++}`);
  const item = await res.json();
  const pred = item.prediction;
  liveState.processed++;
  if (pred.is_bullying) liveState.threats++;
  else liveState.safe++;

  document.getElementById('liveProcessed').textContent = liveState.processed;
  document.getElementById('liveThreats').textContent = liveState.threats;
  document.getElementById('liveSafe').textContent = liveState.safe;

  const feed = document.getElementById('liveFeed');
  const empty = feed.querySelector('.empty-state');
  if (empty) empty.remove();

  const card = document.createElement('div');
  card.className = `feed-card ${pred.is_bullying ? 'flagged' : ''}`;
  const nowStr = new Date().toLocaleTimeString();
  card.innerHTML = `
    <div class="feed-top">
      <div class="feed-meta">
        <strong>${esc(item.platform)}</strong>
        <span>•</span>
        <span>${esc(item.sender)}</span>
        <span>•</span>
        <span>${nowStr}</span>
      </div>
      <div>
        ${pred.is_bullying ? '<span class="pill pill-critical">FLAGGED</span>' : '<span class="pill pill-safe">SAFE</span>'}
        ${riskPill(pred.risk_level)}
      </div>
    </div>
    <div class="feed-msg">${esc(item.message)}</div>
    <div class="feed-footer">
      <span>AI Classification: <strong>${esc(pred.category)}</strong> (${pred.confidence}% confidence)</span>
      <span>Action: ${esc(pred.recommended_action)}</span>
    </div>
  `;
  feed.prepend(card);

  if (item.incident) {
    loadOverview();
  }
}

function startLive() {
  liveState.status = 'RUNNING';
  updateLiveButtons();
  fetchLiveMessage();
  liveState.timer = setInterval(fetchLiveMessage, 2600);
}
function pauseLive() {
  clearInterval(liveState.timer);
  liveState.status = 'PAUSED';
  updateLiveButtons();
}
function resumeLive() {
  liveState.status = 'RUNNING';
  updateLiveButtons();
  liveState.timer = setInterval(fetchLiveMessage, 2600);
}
function stopLive() {
  clearInterval(liveState.timer);
  liveState.status = 'STOPPED';
  updateLiveButtons();
}

// 03. MESSAGE ANALYSIS
async function runMessageAnalysis() {
  const message = document.getElementById('analyzeInput').value.trim();
  if (!message) return;
  const platform = document.getElementById('analyzePlatform').value;
  const sender = document.getElementById('analyzeSender').value.trim() || 'Manual Analysis';

  const btn = document.getElementById('btnAnalyze');
  btn.disabled = true;
  btn.innerHTML = '<i data-lucide="loader-2"></i> Analyzing...';
  lucide.createIcons();

  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, platform, sender, log_if_flagged: true }),
    });
    const data = await res.json();
    const p = data.prediction;

    let bannerClass = 'safe';
    let bannerTitle = p.status || 'NO CYBERBULLYING DETECTED';
    if (p.needs_review) {
      bannerClass = 'warning';
    } else if (p.is_bullying) {
      bannerClass = 'danger';
    }

    let highlighted = esc(message);
    (p.highlighted_tokens || []).forEach((tok) => {
      const re = new RegExp(`(${tok.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
      highlighted = highlighted.replace(re, '<span class="hl-token">$1</span>');
    });

    const probBars = Object.entries(p.probabilities || {}).map(([cls, val]) => `
      <div style="margin-bottom:8px;">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;">
          <span>${esc(cls)}</span><span>${val}%</span>
        </div>
        <div style="height:6px;background:#0B1222;border-radius:4px;overflow:hidden;">
          <div style="height:100%;width:${val}%;background:${cls === p.short_category ? '#477BFF' : '#334155'};"></div>
        </div>
      </div>
    `).join('');

    document.getElementById('analyzeResultCard').innerHTML = `
      <div class="result-banner ${bannerClass}">
        <strong>${bannerTitle}</strong>
        ${riskPill(p.risk_level)}
      </div>
      <div class="result-metrics">
        <div class="result-metric-box"><span>Predicted Category</span><strong>${esc(p.short_category)}</strong></div>
        <div class="result-metric-box"><span>Model Confidence</span><strong>${p.confidence}%</strong></div>
        <div class="result-metric-box"><span>Risk Classification</span><strong>${esc(p.risk_level)}</strong></div>
      </div>
      <div class="highlighted-box">
        <div style="font-size:11px;color:#64748B;margin-bottom:4px;">HIGHLIGHTED MESSAGE</div>
        <div>${highlighted}</div>
      </div>
      <div style="margin-bottom:14px;">
        <div style="font-size:11px;color:#64748B;margin-bottom:4px;">AI EXPLANATION</div>
        <p style="font-size:13px;color:#CBD5E1;">${esc(p.explanation)}</p>
      </div>
      <div style="margin-bottom:16px;">
        <div style="font-size:11px;color:#64748B;margin-bottom:4px;">RECOMMENDED MODERATION ACTION</div>
        <p style="font-size:13px;color:#93C5FD;">${esc(p.recommended_action)}</p>
      </div>
      <div>
        <div style="font-size:11px;color:#64748B;margin-bottom:8px;">CLASS PROBABILITY DISTRIBUTION</div>
        ${probBars}
      </div>
    `;
    if (data.incident) loadOverview();
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i data-lucide="sparkles"></i> Analyze Message';
    lucide.createIcons();
  }
}

// 04. GROUP SAFETY
async function startGroupDemo() {
  if (groupState.running) return;
  if (!groupState.script.length) {
    const res = await fetch('/api/group/script');
    const data = await res.json();
    groupState.script = data.messages;
  }
  if (groupState.index >= groupState.script.length) resetGroupDemo();

  groupState.running = true;
  const chatBox = document.getElementById('groupChatMessages');
  const empty = chatBox.querySelector('.empty-state');
  if (empty) empty.remove();

  const step = async () => {
    if (groupState.index >= groupState.script.length) {
      clearInterval(groupState.timer);
      groupState.running = false;
      return;
    }
    const msg = groupState.script[groupState.index++];
    const res = await fetch('/api/group/scan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(msg),
    });
    const data = await res.json();
    const p = data.prediction;

    groupState.scanned++;
    if (p.is_bullying) groupState.flagged++;
    else groupState.safe++;
    groupState.categories[p.short_category] = (groupState.categories[p.short_category] || 0) + 1;

    document.getElementById('grpScanned').textContent = groupState.scanned;
    document.getElementById('grpFlagged').textContent = groupState.flagged;
    document.getElementById('grpSafe').textContent = groupState.safe;
    document.getElementById('grpIncidents').textContent = groupState.flagged;

    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${p.is_bullying ? 'flagged' : ''}`;
    bubble.innerHTML = `
      <div class="bubble-head">
        <span class="bubble-sender">${esc(data.sender)}</span>
        <span class="bubble-time">${esc(data.time)}</span>
      </div>
      <div class="bubble-text">${esc(data.message)}</div>
      ${p.is_bullying ? `
        <div class="bubble-warning">
          <span>⚠ ${esc(p.short_category)} (${p.confidence}%)</span>
          <span>Logged to Incident Center</span>
        </div>` : ''}
    `;
    chatBox.appendChild(bubble);
    chatBox.scrollTop = chatBox.scrollHeight;

    if (p.is_bullying) {
      const alertsList = document.getElementById('groupAlertsList');
      const note = alertsList.querySelector('.muted-note');
      if (note) note.remove();
      const alertEl = document.createElement('div');
      alertEl.className = 'history-item';
      alertEl.innerHTML = `<strong>${esc(data.sender)}</strong> • <span class="text-red">${esc(p.short_category)}</span> (${p.confidence}%)`;
      alertsList.prepend(alertEl);
    }

    renderChart('groupCategoryChart', {
      type: 'bar',
      data: {
        labels: Object.keys(groupState.categories),
        datasets: [{
          label: 'Messages',
          data: Object.values(groupState.categories),
          backgroundColor: '#477BFF',
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } },
      },
    });
  };

  await step();
  groupState.timer = setInterval(step, 1800);
}

function resetGroupDemo() {
  clearInterval(groupState.timer);
  groupState.running = false;
  groupState.index = 0;
  groupState.scanned = 0;
  groupState.flagged = 0;
  groupState.safe = 0;
  groupState.categories = {};
  document.getElementById('grpScanned').textContent = '0';
  document.getElementById('grpFlagged').textContent = '0';
  document.getElementById('grpSafe').textContent = '0';
  document.getElementById('grpIncidents').textContent = '0';
  document.getElementById('groupAlertsList').innerHTML = '<div class="muted-note">No harmful messages detected yet.</div>';
  document.getElementById('groupChatMessages').innerHTML = `
    <div class="empty-state compact">
      <i data-lucide="messages-square"></i>
      <h3>Ready to Simulate Group Chat</h3>
      <p>Click <strong>Start Demo Conversation</strong> to stream messages one by one.</p>
    </div>
  `;
  lucide.createIcons();
}

// 05. INCIDENT CENTER
async function loadIncidents() {
  const res = await fetch(`/api/incidents?status=${encodeURIComponent(currentIncidentFilter)}`);
  const data = await res.json();
  allIncidents = data.incidents;
  const tbody = document.getElementById('incidentsTableBody');
  if (!allIncidents.length) {
    tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:#64748B;padding:28px;">No incidents match this filter.</td></tr>';
    return;
  }
  tbody.innerHTML = allIncidents.map((inc) => `
    <tr onclick="openIncidentDrawer('${esc(inc.id)}')">
      <td class="mono-id">${esc(inc.id)}</td>
      <td>${esc(inc.date)}</td>
      <td>${esc(inc.platform)}</td>
      <td>${esc(inc.sender)}</td>
      <td class="msg-preview">${esc(inc.message)}</td>
      <td>${esc(inc.short_category)}</td>
      <td>${riskPill(inc.risk)}</td>
      <td>${inc.confidence}%</td>
      <td>${statusPill(inc.status)}</td>
    </tr>
  `).join('');
}

async function openIncidentById(id) {
  switchPage('incidents');
  await loadIncidents();
  openIncidentDrawer(id);
}

function openIncidentDrawer(id) {
  const inc = allIncidents.find((i) => i.id === id);
  if (!inc) return;
  document.getElementById('drawerId').textContent = inc.id;
  document.getElementById('drawerMeta').textContent = `${inc.platform} • ${inc.sender} • ${inc.timestamp}`;

  const historyHtml = (inc.history || []).map((h) => `
    <div class="history-item">
      <div style="color:#93C5FD;font-weight:600;">${esc(h.action)}</div>
      <div style="color:#64748B;font-size:11px;margin-top:2px;">${esc(h.actor)} • ${esc(h.time)}</div>
    </div>
  `).join('');

  document.getElementById('drawerBody').innerHTML = `
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      ${statusPill(inc.status)}
      ${riskPill(inc.risk)}
      <span class="badge-outline">${inc.confidence}% Confidence</span>
      ${inc.hidden ? '<span class="badge-demo">HIDDEN IN DEMO</span>' : ''}
    </div>
    <div class="highlighted-box">
      <div style="font-size:11px;color:#64748B;margin-bottom:4px;">COMPLETE MESSAGE</div>
      <div>${esc(inc.message)}</div>
    </div>
    <div>
      <div style="font-size:11px;color:#64748B;margin-bottom:4px;">AI PREDICTION &amp; CATEGORY</div>
      <strong>${esc(inc.category)}</strong>
    </div>
    <div class="form-group">
      <label for="drawerNoteInput">Teacher / Moderator Notes</label>
      <textarea id="drawerNoteInput" class="textarea-control" rows="3" placeholder="Add review notes...">${esc(inc.notes || '')}</textarea>
    </div>
    <div>
      <div style="font-size:11px;color:#64748B;margin-bottom:8px;">MODERATION ACTIONS</div>
      <div class="drawer-actions-grid">
        <button class="btn-danger" onclick="performIncidentAction('${esc(inc.id)}','confirm')">Confirm Bullying</button>
        <button class="btn-secondary" onclick="performIncidentAction('${esc(inc.id)}','false_positive')">Mark False Positive</button>
        <button class="btn-secondary" onclick="performIncidentAction('${esc(inc.id)}','escalate')">Escalate</button>
        <button class="btn-primary" onclick="performIncidentAction('${esc(inc.id)}','resolve')">Resolve Incident</button>
      </div>
      <button class="btn-secondary" style="width:100%;margin-top:8px;justify-content:center;" onclick="performIncidentAction('${esc(inc.id)}','hide')">
        Hide Message (Demo Environment Only)
      </button>
    </div>
    <div>
      <div style="font-size:11px;color:#64748B;margin-bottom:8px;">MODERATION HISTORY</div>
      <div class="history-list">${historyHtml}</div>
    </div>
  `;
  document.getElementById('drawerBackdrop').classList.add('open');
  document.getElementById('incidentDrawer').classList.add('open');
}

function closeDrawer() {
  document.getElementById('drawerBackdrop').classList.remove('open');
  document.getElementById('incidentDrawer').classList.remove('open');
}

async function performIncidentAction(id, action) {
  const note = document.getElementById('drawerNoteInput')?.value || '';
  const res = await fetch(`/api/incidents/${encodeURIComponent(id)}/action`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, note }),
  });
  if (res.ok) {
    await loadIncidents();
    openIncidentDrawer(id);
    loadOverview();
  }
}

// 06. ANALYTICS & REPORTS
async function loadAnalytics() {
  const days = document.getElementById('analyticsDateFilter').value;
  const res = await fetch(`/api/analytics?days=${days}`);
  const data = await res.json();

  renderChart('analyticsTrendChart', {
    type: 'line',
    data: {
      labels: data.daily_trends.labels,
      datasets: [{
        label: 'Flagged Incidents',
        data: data.daily_trends.values,
        borderColor: '#8865FF',
        backgroundColor: 'rgba(136, 101, 255, 0.16)',
        fill: true,
        tension: 0.35,
      }],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  renderChart('analyticsCatChart', {
    type: 'bar',
    data: {
      labels: Object.keys(data.category_distribution),
      datasets: [{
        label: 'Incidents',
        data: Object.values(data.category_distribution),
        backgroundColor: ['#477BFF', '#8865FF', '#EC4899', '#F59E0B', '#EF4444', '#10B981'],
        borderRadius: 6,
      }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  const pNames = Object.keys(data.platform_comparison);
  renderChart('analyticsPlatformChart', {
    type: 'bar',
    data: {
      labels: pNames,
      datasets: [
        {
          label: 'Flagged',
          data: pNames.map((n) => data.platform_comparison[n].flagged),
          backgroundColor: '#EF4444',
          borderRadius: 6,
        },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  renderChart('analyticsResolutionChart', {
    type: 'doughnut',
    data: {
      labels: Object.keys(data.resolution_stats),
      datasets: [{
        data: Object.values(data.resolution_stats),
        backgroundColor: ['#477BFF', '#8865FF', '#EF4444', '#64748B', '#10B981'],
        borderWidth: 0,
      }],
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: '60%' },
  });
}

// 07. MODEL INTELLIGENCE
async function loadModelIntelligence() {
  const res = await fetch('/api/model-intelligence');
  const data = await res.json();

  document.getElementById('mdlDatasetSize').textContent = data.dataset_size.toLocaleString();
  document.getElementById('mdlTestAcc').textContent = `${data.metrics.testing_accuracy}%`;
  document.getElementById('mdlF1').textContent = `${data.metrics.macro_f1}%`;

  renderChart('modelClassChart', {
    type: 'bar',
    data: {
      labels: data.class_performance.map((c) => c.category),
      datasets: [
        {
          label: 'Accuracy (%)',
          data: data.class_performance.map((c) => c.accuracy),
          backgroundColor: '#477BFF',
          borderRadius: 6,
        },
        {
          label: 'F1-Score (%)',
          data: data.class_performance.map((c) => c.f1),
          backgroundColor: '#8865FF',
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { beginAtZero: true, max: 100 } },
    },
  });

  document.getElementById('modelReportBody').innerHTML = data.class_performance.map((c) => `
    <tr>
      <td><strong>${esc(c.category)}</strong></td>
      <td>${c.precision}%</td>
      <td>${c.recall}%</td>
      <td>${c.f1}%</td>
      <td>${c.accuracy}%</td>
      <td>${c.support.toLocaleString()}</td>
    </tr>
  `).join('');

  document.getElementById('pipelineSteps').innerHTML = data.pipeline_steps.map((s) => `
    <div class="pipeline-step">
      <div class="step-num">STEP ${esc(s.step)}</div>
      <h4>${esc(s.title)}</h4>
      <p>${esc(s.detail)}</p>
    </div>
  `).join('');
}

// Init
document.addEventListener('DOMContentLoaded', () => {
  lucide.createIcons();
  document.getElementById('currentDate').textContent = new Date().toLocaleDateString('en-US', {
    weekday: 'short', month: 'short', day: 'numeric', year: 'numeric',
  });

  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchPage(btn.dataset.page));
  });
  document.querySelectorAll('[data-nav]').forEach((btn) => {
    btn.addEventListener('click', () => switchPage(btn.dataset.nav));
  });
  document.getElementById('notifBtn').addEventListener('click', () => switchPage('incidents'));

  // Live Monitoring
  document.getElementById('btnLiveStart').addEventListener('click', startLive);
  document.getElementById('btnLivePause').addEventListener('click', pauseLive);
  document.getElementById('btnLiveResume').addEventListener('click', resumeLive);
  document.getElementById('btnLiveStop').addEventListener('click', stopLive);

  // Message Analysis
  document.querySelectorAll('.chip-btn').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.getElementById('analyzeInput').value = chip.dataset.example;
    });
  });
  document.getElementById('btnAnalyze').addEventListener('click', runMessageAnalysis);
  document.getElementById('btnClearAnalyze').addEventListener('click', () => {
    document.getElementById('analyzeInput').value = '';
    document.getElementById('analyzeSender').value = '';
  });

  // Group Safety
  document.getElementById('btnStartGroupDemo').addEventListener('click', startGroupDemo);
  document.getElementById('btnResetGroupDemo').addEventListener('click', resetGroupDemo);

  // Incident Center
  document.querySelectorAll('#incidentFilterTabs .tab-btn').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('#incidentFilterTabs .tab-btn').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      currentIncidentFilter = tab.dataset.status;
      loadIncidents();
    });
  });
  document.getElementById('closeDrawerBtn').addEventListener('click', closeDrawer);
  document.getElementById('drawerBackdrop').addEventListener('click', closeDrawer);
  document.getElementById('btnExportIncidentsCsv').addEventListener('click', () => {
    window.location.href = '/api/incidents/export.csv';
  });

  // Analytics
  document.getElementById('analyticsDateFilter').addEventListener('change', loadAnalytics);
  document.getElementById('btnAnalyticsCsv').addEventListener('click', () => {
    window.location.href = '/api/incidents/export.csv';
  });
  document.getElementById('btnPrintReport').addEventListener('click', () => window.print());

  // Settings Modal
  document.getElementById('openSettingsBtn').addEventListener('click', () => {
    document.getElementById('settingsModal').classList.add('open');
  });
  document.getElementById('closeSettingsBtn').addEventListener('click', () => {
    document.getElementById('settingsModal').classList.remove('open');
  });

  loadOverview();
});
