/* SignBridge AI — ISL Dataset & Training Studio Controller */
(() => {
  'use strict';

  const el = (id) => document.getElementById(id);

  const studioVideo = el('studio-video');
  const studioPlaceholder = el('studio-placeholder');
  const btnStudioCam = el('btn-studio-cam');
  const btnRecordSeq = el('btn-record-seq');
  const btnCancelRec = el('btn-cancel-rec');
  const recLabelSelect = el('rec-label-select');
  const recExtractor = el('rec-extractor');
  const recStatusPill = el('rec-status-pill');
  const recMessage = el('rec-message');
  const recProgressBar = el('rec-progress-bar');
  const recProgressLabel = el('rec-progress-label');

  const newLabelInput = el('new-label-input');
  const labelsTbody = el('labels-tbody');
  const validationOutput = el('validation-output');
  const modelsTbody = el('models-tbody');

  const trainStatusPill = el('train-status-pill');
  const trainMessage = el('train-message');
  const trainPct = el('train-pct');
  const trainBar = el('train-bar');
  const trainMetrics = el('train-metrics');
  const toastEl = el('toast');

  let cameraOn = false;
  let stateTimer = null;
  let trainTimer = null;
  let lastSavedSeq = '';
  let toastTimer = null;

  function showToast(msg, dur = 2400) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), dur);
  }

  async function reqJSON(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  async function toggleCamera() {
    if (!cameraOn) {
      try {
        await reqJSON('/api/start_camera', { method: 'POST' });
        cameraOn = true;
        studioVideo.src = `/video_feed?t=${Date.now()}`;
        studioVideo.classList.remove('hidden');
        studioPlaceholder.classList.add('hidden');
        btnStudioCam.textContent = '⏹ Stop Camera';
        startPolling();
      } catch (e) {
        showToast(e.message, 3200);
      }
    } else {
      await reqJSON('/api/stop_camera', { method: 'POST' }).catch(() => {});
      cameraOn = false;
      studioVideo.src = '';
      studioVideo.classList.add('hidden');
      studioPlaceholder.classList.remove('hidden');
      btnStudioCam.textContent = '▶ Start Camera';
      stopPolling();
    }
  }

  btnStudioCam.addEventListener('click', toggleCamera);

  function startPolling() {
    stopPolling();
    stateTimer = setInterval(pollRecording, 250);
  }

  function stopPolling() {
    if (stateTimer) {
      clearInterval(stateTimer);
      stateTimer = null;
    }
  }

  async function pollRecording() {
    try {
      const state = await reqJSON('/api/state');
      const rec = state.recording || {};
      recStatusPill.textContent = rec.status || 'idle';
      recMessage.textContent = rec.message || 'Ready to record.';
      const cap = rec.frames_captured || 0;
      const total = rec.sequence_length || 20;
      recProgressLabel.textContent = `${cap} / ${total}`;
      recProgressBar.style.width = `${Math.round((cap / total) * 100)}%`;

      const active = Boolean(rec.active);
      btnRecordSeq.disabled = active;
      btnCancelRec.classList.toggle('hidden', !active);

      if (rec.status === 'saved' && rec.saved) {
        const key = `${rec.saved.label}-${rec.saved.sequence_id}`;
        if (key !== lastSavedSeq) {
          lastSavedSeq = key;
          recProgressBar.style.width = '100%';
          recProgressLabel.textContent = `${total} / ${total}`;
          showToast(`Saved ${rec.saved.label} sequence #${rec.saved.sequence_id}`);
          loadLabels();
        }
      }
      const ac = state.alphabet_capture || {};
      if (ac.message) {
        el('alpha-msg').textContent = ac.message;
      }
      if (ac.status === 'done' && ac.remaining === 0 && ac.saved > 0) {
        loadAlphabetStatus();
      }
    } catch (_) {}
  }

  btnRecordSeq.addEventListener('click', async () => {
    const label = recLabelSelect.value;
    if (!label) {
      showToast('Create or select a label first');
      return;
    }
    try {
      if (!cameraOn) {
        await toggleCamera();
      }
      await reqJSON('/api/studio/record', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          label,
          countdown_seconds: 2,
          extractor_mode: recExtractor.value,
        }),
      });
      startPolling();
    } catch (e) {
      showToast(e.message, 3200);
    }
  });

  btnCancelRec.addEventListener('click', async () => {
    await reqJSON('/api/studio/record/cancel', { method: 'POST' }).catch(() => {});
  });

  async function loadLabels() {
    try {
      const data = await reqJSON('/api/studio/labels');
      const labels = data.labels || [];
      const currentVal = recLabelSelect.value;

      recLabelSelect.innerHTML = '';
      labelsTbody.innerHTML = '';

      if (!labels.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Create a label on the right first';
        recLabelSelect.appendChild(opt);

        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 5;
        td.style.color = 'var(--muted)';
        td.textContent = 'No dataset labels recorded yet.';
        tr.appendChild(td);
        labelsTbody.appendChild(tr);
        return;
      }

      labels.forEach((item) => {
        const opt = document.createElement('option');
        opt.value = item.label;
        opt.textContent = `${item.label} (${item.valid_sequences} seq)`;
        recLabelSelect.appendChild(opt);

        const tr = document.createElement('tr');
        const c1 = document.createElement('td');
        c1.textContent = item.label;
        const c2 = document.createElement('td');
        c2.textContent = String(item.sequence_count);
        const c3 = document.createElement('td');
        c3.textContent = String(item.valid_sequences);
        const c4 = document.createElement('td');
        c4.textContent = item.extractor_mode;
        const c5 = document.createElement('td');
        const del = document.createElement('button');
        del.className = 'btn btn-danger btn-sm';
        del.textContent = 'Delete';
        del.addEventListener('click', async () => {
          if (!confirm(`Delete all recorded sequences for "${item.label}"?`)) return;
          try {
            await reqJSON(`/api/studio/labels/${encodeURIComponent(item.label)}`, {
              method: 'DELETE',
            });
            showToast(`Deleted ${item.label}`);
            loadLabels();
          } catch (e) {
            showToast(e.message);
          }
        });
        c5.appendChild(del);
        tr.append(c1, c2, c3, c4, c5);
        labelsTbody.appendChild(tr);
      });

      if (currentVal && Array.from(recLabelSelect.options).some((o) => o.value === currentVal)) {
        recLabelSelect.value = currentVal;
      }
    } catch (e) {
      showToast(e.message);
    }
  }

  el('btn-create-label').addEventListener('click', async () => {
    const raw = newLabelInput.value.trim();
    if (!raw) return;
    try {
      const data = await reqJSON('/api/studio/labels', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label: raw }),
      });
      newLabelInput.value = '';
      showToast(`Created label "${data.label}"`);
      await loadLabels();
      recLabelSelect.value = data.label;
    } catch (e) {
      showToast(e.message, 3200);
    }
  });

  el('btn-refresh-labels').addEventListener('click', loadLabels);

  el('btn-validate').addEventListener('click', async () => {
    try {
      const v = await reqJSON('/api/studio/validate');
      validationOutput.innerHTML = '';
      const summary = document.createElement('div');
      summary.className = `banner ${v.ready_to_train ? 'info' : 'warn'}`;
      summary.style.marginTop = '0';
      summary.textContent =
        `Classes: ${v.total_classes} · Valid sequences: ${v.total_valid_sequences} · ` +
        `Invalid: ${v.total_invalid_sequences} · Ready to train: ${v.ready_to_train ? 'Yes' : 'No'}`;
      validationOutput.appendChild(summary);

      if (v.issues && v.issues.length) {
        const ul = document.createElement('ul');
        ul.style.margin = '10px 0 0 18px';
        ul.style.color = 'var(--text-secondary)';
        v.issues.forEach((msg) => {
          const li = document.createElement('li');
          li.textContent = msg;
          ul.appendChild(li);
        });
        validationOutput.appendChild(ul);
      }
    } catch (e) {
      showToast(e.message);
    }
  });

  async function loadModels() {
    try {
      const data = await reqJSON('/api/models');
      const activeId = data.active_model_id;
      modelsTbody.innerHTML = '';

      (data.models || []).forEach((m) => {
        const tr = document.createElement('tr');
        const c1 = document.createElement('td');
        c1.textContent = `${m.id}`;
        const c2 = document.createElement('td');
        c2.textContent = String(m.num_classes || '—');
        const c3 = document.createElement('td');
        c3.textContent = m.extractor_mode || 'legacy_v1';
        const c4 = document.createElement('td');
        const met = m.metrics || {};
        c4.textContent =
          met.val_accuracy !== undefined
            ? `Val Acc ${met.val_accuracy}%`
            : met.reported_val_accuracy !== undefined
            ? `Reported ${met.reported_val_accuracy}%`
            : '—';
        const c5 = document.createElement('td');
        if (m.id === activeId) {
          const badge = document.createElement('span');
          badge.className = 'pill ok';
          badge.textContent = 'Active';
          c5.appendChild(badge);
        } else {
          const btn = document.createElement('button');
          btn.className = 'btn btn-ghost btn-sm';
          btn.textContent = 'Activate';
          btn.addEventListener('click', async () => {
            try {
              await reqJSON('/api/models/activate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_id: m.id }),
              });
              showToast(`Activated model ${m.id}`);
              loadModels();
            } catch (e) {
              showToast(e.message, 3200);
            }
          });
          c5.appendChild(btn);
        }
        tr.append(c1, c2, c3, c4, c5);
        modelsTbody.appendChild(tr);
      });
    } catch (e) {
      showToast(e.message);
    }
  }

  el('btn-refresh-models').addEventListener('click', loadModels);

  el('btn-start-train').addEventListener('click', async () => {
    try {
      await reqJSON('/api/studio/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_name: el('train-model-name').value.trim() || 'SignBridge Custom LSTM',
          epochs: Number(el('train-epochs').value) || 40,
          extractor_mode: recExtractor.value,
        }),
      });
      showToast('Training started');
      pollTrain();
    } catch (e) {
      showToast(e.message, 3600);
    }
  });

  async function pollTrain() {
    clearTimeout(trainTimer);
    try {
      const s = await reqJSON('/api/studio/train/status');
      trainStatusPill.textContent = s.status || 'idle';
      trainMessage.textContent = s.message || 'Ready';
      trainPct.textContent = `${s.progress || 0}%`;
      trainBar.style.width = `${s.progress || 0}%`;

      if (s.metrics) {
        trainMetrics.classList.remove('hidden');
        trainMetrics.textContent =
          `Saved model ${s.model_id} · Accuracy: ${s.metrics.accuracy}% · ` +
          `Macro F1: ${s.metrics.macro_f1}%`;
      }
      if (s.status === 'running') {
        trainTimer = setTimeout(pollTrain, 800);
      } else if (s.status === 'completed') {
        loadModels();
      }
    } catch (_) {}
  }

  window.addEventListener('beforeunload', () => {
    if (cameraOn && navigator.sendBeacon) {
      navigator.sendBeacon('/api/stop_camera', '');
    }
  });

  async function loadAlphabetStatus() {
    try {
      const d = await reqJSON('/api/alphabet/status');
      const m = d.model || {};
      const pill = el('alpha-status-pill');
      if (m.loaded) {
        pill.textContent = `${m.num_classes} classes (${m.accuracy ?? '?'}%)`;
        pill.className = 'pill ok';
      } else {
        pill.textContent = 'Not trained';
        pill.className = 'pill warn';
      }
      const grid = el('alpha-counts');
      grid.innerHTML = '';
      const entries = Object.entries(d.counts || {});
      entries.forEach(([lbl, cnt]) => {
        const chip = document.createElement('span');
        chip.className = 'vocab-chip';
        chip.textContent = `${lbl}: ${cnt}`;
        grid.appendChild(chip);
      });
    } catch (_) {}
  }

  el('btn-alpha-capture').addEventListener('click', async () => {
    const label = el('alpha-label-input').value.trim().toUpperCase();
    const count = Number(el('alpha-count-input').value) || 30;
    if (!label) {
      showToast('Enter a letter like A, B, or C');
      return;
    }
    try {
      if (!cameraOn) await toggleCamera();
      await reqJSON('/api/alphabet/capture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label, count }),
      });
      showToast(`Capturing ${count} frames for ${label}`);
      startPolling();
    } catch (e) {
      showToast(e.message, 3200);
    }
  });

  el('btn-alpha-train').addEventListener('click', async () => {
    el('alpha-msg').textContent = 'Training A–Z alphabet classifier...';
    try {
      const d = await reqJSON('/api/alphabet/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 35 }),
      });
      el('alpha-msg').textContent =
        `Trained! Validation accuracy: ${d.metrics.accuracy}% across ${d.metrics.labels.length} classes (${d.metrics.total_samples} samples).`;
      showToast('Alphabet model ready!');
      loadAlphabetStatus();
    } catch (e) {
      el('alpha-msg').textContent = e.message;
      showToast(e.message, 3500);
    }
  });

  el('btn-alpha-upload').addEventListener('click', async () => {
    const f = el('alpha-csv-input').files[0];
    if (!f) {
      showToast('Choose a .csv file first');
      return;
    }
    const fd = new FormData();
    fd.append('file', f);
    try {
      const res = await fetch('/api/alphabet/import_csv', { method: 'POST', body: fd });
      const d = await res.json();
      if (!res.ok) throw new Error(d.error || 'Upload failed');
      el('alpha-msg').textContent = `Imported CSV! ${Object.keys(d.counts || {}).length} classes ready to train.`;
      loadAlphabetStatus();
    } catch (e) {
      showToast(e.message, 3200);
    }
  });

  loadLabels();
  loadModels();
  loadAlphabetStatus();
  pollTrain();
})();
