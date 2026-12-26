/* SignBridge AI — Main Translator Frontend Controller */
(() => {
  'use strict';

  const el = (id) => document.getElementById(id);

  const state = {
    pollingTimer: null,
    cameraRunning: false,
    currentSentence: '',
    sentenceRevision: 0,
    lastSpokenSentence: '',
    lastSpokenLang: 'English',
    lastSpokenTranslation: '',
    autoSpeakInFlight: false,
    audioUrl: null,
    speakAbort: null,
    isEditing: false,
    selectedLanguage: 'English',
    offlineEnglishAvailable: false,
    recognitionMode: 'words',
    alphabetLoaded: false,
  };

  // DOM references
  const videoFeed = el('video-feed');
  const camPlaceholder = el('cam-placeholder');
  const camOverlays = el('cam-overlays');
  const camError = el('cam-error');
  const camFpsPill = el('cam-fps-pill');
  const camStatePill = el('cam-state-pill');
  const btnStartCam = el('btn-start-cam');
  const btnStopCam = el('btn-stop-cam');
  const toggleLandmarks = el('toggle-landmarks');
  const toggleMirror = el('toggle-mirror');

  const overlayHands = el('overlay-hands');
  const overlayBuffer = el('overlay-buffer');

  const currentSignEl = el('current-sign');
  const confidenceValEl = el('confidence-val');
  const confBar = el('conf-bar');
  const holdBar = el('hold-bar');
  const holdPct = el('hold-pct');
  const holdCaption = el('hold-caption');
  const topkRow = el('topk-row');
  const recStatusPill = el('rec-status-pill');
  const btnModeWords = el('btn-mode-words');
  const btnModeAlpha = el('btn-mode-alpha');
  const alphaMissingNote = el('alpha-missing-note');
  const spelledWordPanel = el('spelled-word-panel');
  const spelledWordDisplay = el('spelled-word-display');
  const alphaHoldPct = el('alpha-hold-pct');
  const trackingDetailPill = el('tracking-detail-pill');
  const pendingCard = el('pending-card');
  const pendingWordEl = el('pending-word');
  const sliderThreshold = el('slider-threshold');
  const sliderThresholdVal = el('slider-threshold-val');
  const thresholdDisplay = el('threshold-display');
  const toggleAutoAdd = el('toggle-auto-add');
  const labelWarning = el('label-warning');

  const sentenceArea = el('sentence-area');
  const wordCountPill = el('word-count-pill');
  const editPanel = el('edit-panel');
  const editTextarea = el('edit-textarea');
  const btnToggleEdit = el('btn-toggle-edit');
  const customWordInput = el('custom-word-input');

  const langSelect = el('lang-select');
  const langPills = Array.from(document.querySelectorAll('.lang-pill'));
  const selectedLangPill = el('selected-lang-pill');
  const translatedTextEl = el('translated-text');
  const providerBadge = el('provider-badge');
  const speakingEq = el('speaking-eq');
  const toggleAutoSpeak = el('toggle-auto-speak');
  const sliderSpeed = el('slider-speed');
  const sliderSpeedVal = el('slider-speed-val');
  const voiceCapabilityNote = el('voice-capability-note');
  const speechError = el('speech-error');
  const audioPlayer = el('audio-player');
  const toastEl = el('toast');

  // Status bar
  const dotCamera = el('dot-camera');
  const statusCamera = el('status-camera');
  const dotModel = el('dot-model');
  const statusModel = el('status-model');
  const dotTracking = el('dot-tracking');
  const statusTracking = el('status-tracking');
  const dotVoice = el('dot-voice');
  const statusVoice = el('status-voice');
  const dotNet = el('dot-net');
  const statusNet = el('status-net');

  let toastTimer = null;
  function showToast(msg, duration = 2400) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), duration);
  }

  function setDot(dot, mode) {
    dot.className = 'status-dot' + (mode ? ` ${mode}` : '');
  }

  function showError(banner, msg) {
    if (!msg) {
      banner.classList.add('hidden');
      banner.textContent = '';
      return;
    }
    banner.textContent = msg;
    banner.classList.remove('hidden');
  }

  async function postJSON(url, body = {}) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  // =========================
  // SYSTEM STATUS
  // =========================

  async function refreshSystemStatus() {
    try {
      const res = await fetch('/api/status');
      const data = await res.json();

      // Model
      if (data.model && data.model.loaded) {
        setDot(dotModel, 'ok');
        statusModel.textContent = `${data.model.model_id} (${data.model.vocabulary_count} signs)`;
        if (data.model.label_warning) {
          labelWarning.textContent = data.model.label_warning;
          labelWarning.classList.remove('hidden');
        }
        const thrPct = Math.round((data.model.confidence_threshold || 0.55) * 100);
        sliderThreshold.value = String(thrPct);
        sliderThresholdVal.textContent = `${thrPct}%`;
        thresholdDisplay.textContent = `Threshold: ${thrPct}%`;
      } else {
        setDot(dotModel, 'err');
        statusModel.textContent = 'Model Error';
        showError(camError, data.model?.error || 'AI model failed to load.');
      }

      // Speech
      const sp = data.speech || {};
      if (data.alphabet) {
        state.alphabetLoaded = Boolean(data.alphabet.loaded);
        if (state.recognitionMode === 'alphabet') {
          alphaMissingNote.classList.toggle('hidden', state.alphabetLoaded);
        }
      }
      const off = sp.offline || {};
      state.offlineEnglishAvailable = Boolean(off.english_offline) || 'speechSynthesis' in window;

      if (sp.gtts_available && sp.gtts_supports_telugu && sp.gtts_supports_hindi) {
        setDot(dotVoice, 'ok');
        statusVoice.textContent = 'gTTS EN / TE / HI ready';
      } else if (sp.gtts_available) {
        setDot(dotVoice, 'warn');
        statusVoice.textContent = 'gTTS partial';
      } else {
        setDot(dotVoice, 'err');
        statusVoice.textContent = 'TTS unavailable';
      }

      const offlineList = [];
      if (off.english_offline) offlineList.push('English offline voice installed');
      if (off.telugu_offline) offlineList.push('Telugu offline voice installed');
      if (off.hindi_offline) offlineList.push('Hindi offline voice installed');

      const missingOnlineOnly = [];
      if (!off.telugu_offline) missingOnlineOnly.push('Telugu');
      if (!off.hindi_offline) missingOnlineOnly.push('Hindi');

      voiceCapabilityNote.textContent =
        `${offlineList.length ? offlineList.join(' · ') + '. ' : ''}` +
        (missingOnlineOnly.length
          ? `${missingOnlineOnly.join(' and ')} use gTTS over the internet (no Windows offline voice pack detected for them).`
          : 'All three primary languages have offline OS voice packs.');

      // Online status indicator
      if (sp.last_online_ok === true || data.translation?.last_online_ok === true) {
        setDot(dotNet, 'ok');
        statusNet.textContent = 'Connected';
      } else if (sp.last_online_ok === false && data.translation?.last_online_ok === false) {
        setDot(dotNet, 'err');
        statusNet.textContent = 'Offline / Blocked';
      } else {
        setDot(dotNet, navigator.onLine ? 'active' : 'warn');
        statusNet.textContent = navigator.onLine ? 'Online (Ready)' : 'Offline';
      }
    } catch (err) {
      setDot(dotModel, 'err');
      statusModel.textContent = 'Server unreachable';
    }
  }

  // =========================
  // CAMERA CONTROLS
  // =========================

  async function startCamera() {
    showError(camError, '');
    btnStartCam.disabled = true;
    btnStartCam.textContent = 'Starting...';
    setDot(dotCamera, 'warn');
    statusCamera.textContent = 'Starting...';

    try {
      await postJSON('/api/start_camera');
      state.cameraRunning = true;
      videoFeed.src = `/video_feed?t=${Date.now()}`;
      videoFeed.classList.remove('hidden');
      camPlaceholder.classList.add('hidden');
      camOverlays.classList.remove('hidden');
      btnStartCam.classList.add('hidden');
      btnStopCam.classList.remove('hidden');
      camStatePill.textContent = 'Live';
      camStatePill.className = 'pill ok';
      setDot(dotCamera, 'ok');
      statusCamera.textContent = 'Connected';
      startPolling();
      showToast('Camera started — hold a sign steady to translate');
    } catch (err) {
      state.cameraRunning = false;
      setDot(dotCamera, 'err');
      statusCamera.textContent = 'Error';
      camStatePill.textContent = 'Error';
      camStatePill.className = 'pill err';
      showError(camError, err.message);
      showToast('Could not open webcam', 3200);
    } finally {
      btnStartCam.disabled = false;
      btnStartCam.textContent = '▶ Start Camera';
    }
  }

  async function stopCamera() {
    try {
      await postJSON('/api/stop_camera');
    } catch (_) {
      // ignore network error on stop
    }
    state.cameraRunning = false;
    stopPolling();
    videoFeed.src = '';
    videoFeed.classList.add('hidden');
    camOverlays.classList.add('hidden');
    camPlaceholder.classList.remove('hidden');
    btnStopCam.classList.add('hidden');
    btnStartCam.classList.remove('hidden');
    camStatePill.textContent = 'Offline';
    camStatePill.className = 'pill';
    camFpsPill.textContent = '0 FPS';
    setDot(dotCamera, '');
    statusCamera.textContent = 'Stopped';
    setDot(dotTracking, '');
    statusTracking.textContent = 'Idle';
    trackingDetailPill.textContent = 'Hands: None';
    pendingCard.classList.add('hidden');
    currentSignEl.textContent = 'Camera stopped';
    currentSignEl.className = 'current-sign idle';
    confidenceValEl.textContent = '0%';
    confBar.style.width = '0%';
    holdBar.style.width = '0%';
    holdPct.textContent = '0%';
  }

  videoFeed.addEventListener('error', () => {
    if (state.cameraRunning) {
      showError(camError, 'Video stream interrupted. Click Start Camera to reconnect.');
    }
  });

  btnStartCam.addEventListener('click', startCamera);
  btnStopCam.addEventListener('click', stopCamera);

  toggleLandmarks.addEventListener('change', () => {
    postJSON('/api/camera_options', { show_landmarks: toggleLandmarks.checked }).catch(() => {});
  });

  toggleMirror.addEventListener('change', () => {
    postJSON('/api/camera_options', { mirror: toggleMirror.checked }).catch(() => {});
  });

  // =========================
  // LIVE STATE POLLING
  // =========================

  function startPolling() {
    stopPolling();
    pollState();
    state.pollingTimer = setInterval(pollState, 150);
  }

  function stopPolling() {
    if (state.pollingTimer) {
      clearInterval(state.pollingTimer);
      state.pollingTimer = null;
    }
  }

  async function pollState() {
    try {
      const res = await fetch('/api/state');
      if (!res.ok) return;
      const data = await res.json();
      renderState(data);
    } catch (_) {
      // transient failure during stop
    }
  }

  function renderState(data) {
    // Camera & tracking status
    const fps = data.camera_fps || 0;
    const ms = data.inference_ms ? ` · ${data.inference_ms}ms` : '';
    camFpsPill.textContent = `${fps} FPS${ms}`;
    if (data.camera_error) {
      showError(camError, data.camera_error);
      setDot(dotCamera, 'err');
      statusCamera.textContent = 'Error';
    }

    const trackingMap = {
      both: 'Both hands',
      left: 'Left hand',
      right: 'Right hand',
      none: 'No hands',
    };
    const trackText = trackingMap[data.tracking_status] || 'No hands';
    overlayHands.textContent = trackText;
    overlayBuffer.textContent = `Buffer: ${data.buffer_fill || 0}/${data.buffer_size || 20}`;
    trackingDetailPill.textContent = `Hands: ${trackText}`;
    if (data.tracking_status !== 'none') {
      setDot(dotTracking, 'ok');
      statusTracking.textContent = trackText;
    } else if (data.camera_running) {
      setDot(dotTracking, 'warn');
      statusTracking.textContent = 'Show hands';
    }

    // Recognition readout
    const recMap = {
      idle: ['Idle', 'pill'],
      ready: ['Ready', 'pill'],
      detecting: ['Detecting...', 'pill teal'],
      held: ['Confirm?', 'pill warn'],
      cooldown: ['Transition', 'pill'],
      confirmed: ['Added ✓', 'pill ok'],
    };
    const [recText, recCls] = recMap[data.recognition_status] || ['Idle', 'pill'];
    recStatusPill.textContent = recText;
    recStatusPill.className = recCls;

    if (data.current_sign) {
      currentSignEl.textContent = data.current_sign.replace(/_/g, ' ');
      currentSignEl.className = 'current-sign';
      confidenceValEl.textContent = `${Math.round(data.confidence)}%`;
      confBar.style.width = `${Math.min(100, data.confidence)}%`;
    } else if (data.current_sign_raw === 'NO_SIGN' || !data.hands_count) {
      currentSignEl.textContent = data.hands_count ? 'Neutral / NO SIGN' : 'No hands detected';
      currentSignEl.className = 'current-sign idle';
      confidenceValEl.textContent = '0%';
      confBar.style.width = '0%';
    } else {
      currentSignEl.textContent = data.current_sign_raw
        ? `Low conf: ${data.current_sign_raw.replace(/_/g, ' ')}`
        : 'Analyzing...';
      currentSignEl.className = 'current-sign idle';
      confidenceValEl.textContent = `${Math.round(data.raw_confidence || 0)}%`;
      confBar.style.width = `${Math.min(100, data.raw_confidence || 0)}%`;
    }

    // Hold bar
    const hp = data.recognition_mode === 'alphabet'
      ? (data.alphabet_hold_progress || 0)
      : (data.hold_progress || 0);
    holdBar.style.width = `${hp}%`;
    holdPct.textContent = `${hp}%`;
    if (data.recognition_mode === 'alphabet') {
      alphaHoldPct.textContent = `${hp}%`;
      spelledWordDisplay.textContent = data.spelled_word || '—';
    }
    if (data.recognition_status === 'cooldown') {
      holdCaption.textContent = 'Lower hand or switch sign before repeating';
    } else if (data.current_sign) {
      holdCaption.textContent = data.auto_add
        ? `Holding ${data.current_sign.replace(/_/g, ' ')} — auto-adding...`
        : `Holding ${data.current_sign.replace(/_/g, ' ')} — confirm below`;
    } else {
      holdCaption.textContent = 'Hold a sign steady to add it to your sentence';
    }

    // Top-K candidates (safely rendered via textContent)
    topkRow.innerHTML = '';
    if (Array.isArray(data.top_k)) {
      data.top_k.forEach((cand) => {
        const chip = document.createElement('span');
        chip.className = 'pill';
        chip.textContent = `${cand.label.replace(/_/g, ' ')} ${cand.confidence}%`;
        topkRow.appendChild(chip);
      });
    }

    // Pending confirmation card (Confirm mode)
    if (data.pending_word && !data.auto_add) {
      pendingWordEl.textContent = (data.pending_word_display || data.pending_word).toUpperCase();
      pendingCard.classList.remove('hidden');
    } else {
      pendingCard.classList.add('hidden');
    }

    // Sentence
    state.currentSentence = data.sentence || '';
    state.sentenceRevision = data.revision || 0;
    renderSentence(data.sentence_words || [], state.currentSentence);

    // Optional Auto-Speak once after 2.5s pause with new spoken changes
    if (
      toggleAutoSpeak.checked &&
      data.has_unspoken_changes &&
      state.currentSentence &&
      !state.autoSpeakInFlight &&
      !data.hands_count &&
      typeof data.seconds_since_word === 'number' &&
      data.seconds_since_word >= 2.5 &&
      !state.isEditing
    ) {
      state.autoSpeakInFlight = true;
      speakMessage(state.currentSentence, state.selectedLanguage, {
        revision: state.sentenceRevision,
      }).finally(() => {
        state.autoSpeakInFlight = false;
      });
    }
  }

  function renderSentence(words, fullSentence) {
    wordCountPill.textContent = `${words.length} ${words.length === 1 ? 'word' : 'words'}`;
    sentenceArea.innerHTML = '';

    if (!words.length && !fullSentence) {
      const span = document.createElement('span');
      span.className = 'sentence-empty';
      span.textContent = 'Your recognized sentence will appear here as you sign...';
      sentenceArea.appendChild(span);
      return;
    }

    words.forEach((word, idx) => {
      const chip = document.createElement('span');
      chip.className = 'word-chip';
      const txt = document.createElement('span');
      txt.textContent = word;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip-remove';
      btn.setAttribute('aria-label', `Remove ${word}`);
      btn.textContent = '×';
      btn.addEventListener('click', async () => {
        try {
          const updated = await postJSON('/api/remove_word_at', { index: idx });
          renderSentence(updated.sentence_words || [], updated.sentence || '');
          state.currentSentence = updated.sentence || '';
        } catch (err) {
          showToast(err.message);
        }
      });
      chip.appendChild(txt);
      chip.appendChild(btn);
      sentenceArea.appendChild(chip);
    });
  }

  // =========================
  // WORDS / LETTERS (A–Z) MODE
  // =========================

  async function switchMode(mode) {
    try {
      const data = await postJSON('/api/mode', { mode });
      state.recognitionMode = data.mode;
      state.alphabetLoaded = Boolean(data.alphabet?.loaded);
      const isAlpha = data.mode === 'alphabet';
      btnModeWords.className = isAlpha ? 'btn btn-ghost btn-sm' : 'btn btn-primary btn-sm';
      btnModeAlpha.className = isAlpha ? 'btn btn-primary btn-sm' : 'btn btn-ghost btn-sm';
      spelledWordPanel.classList.toggle('hidden', !isAlpha);
      alphaMissingNote.classList.toggle('hidden', !isAlpha || state.alphabetLoaded);
      showToast(
        isAlpha
          ? (state.alphabetLoaded ? 'Letters (A–Z) mode active' : 'No A–Z model trained yet — open ISL Studio')
          : 'Words (27 ISL signs) mode active'
      );
    } catch (e) {
      showToast(e.message);
    }
  }

  btnModeWords.addEventListener('click', () => switchMode('words'));
  btnModeAlpha.addEventListener('click', () => switchMode('alphabet'));

  async function sendLetterAction(action) {
    try {
      const data = await postJSON('/api/letter_action', { action });
      spelledWordDisplay.textContent = data.spelled_word || '—';
      if (action === 'space') {
        renderSentence(data.sentence_words || [], data.sentence || '');
        state.currentSentence = data.sentence || '';
      }
    } catch (e) {
      showToast(e.message);
    }
  }

  el('btn-letter-space').addEventListener('click', () => sendLetterAction('space'));
  el('btn-letter-back').addEventListener('click', () => sendLetterAction('backspace'));
  el('btn-letter-clear').addEventListener('click', () => sendLetterAction('clear'));

  // =========================
  // RECOGNITION SETTINGS
  // =========================

  sliderThreshold.addEventListener('input', () => {
    const pct = Number(sliderThreshold.value);
    sliderThresholdVal.textContent = `${pct}%`;
    thresholdDisplay.textContent = `Threshold: ${pct}%`;
  });

  sliderThreshold.addEventListener('change', () => {
    const value = Number(sliderThreshold.value) / 100;
    postJSON('/api/settings', { confidence_threshold: value })
      .then(() => showToast(`Confidence threshold set to ${sliderThreshold.value}%`))
      .catch((e) => showToast(e.message));
  });

  toggleAutoAdd.addEventListener('change', () => {
    postJSON('/api/settings', { auto_add: toggleAutoAdd.checked })
      .then(() => {
        showToast(
          toggleAutoAdd.checked
            ? 'Auto-Add ON: steady signs join your sentence automatically'
            : 'Confirm Mode ON: confirm each held sign manually'
        );
      })
      .catch((e) => showToast(e.message));
  });

  el('btn-confirm').addEventListener('click', async () => {
    try {
      const data = await postJSON('/api/confirm_word');
      pendingCard.classList.add('hidden');
      renderSentence(data.sentence_words || [], data.sentence || '');
      state.currentSentence = data.sentence || '';
      if (data.added) showToast(`Added "${data.added}"`);
    } catch (e) {
      showToast(e.message);
    }
  });

  el('btn-skip').addEventListener('click', async () => {
    try {
      await postJSON('/api/skip_word');
      pendingCard.classList.add('hidden');
      showToast('Sign skipped');
    } catch (e) {
      showToast(e.message);
    }
  });

  // =========================
  // SENTENCE CONTROLS
  // =========================

  async function addCustomWord() {
    const text = customWordInput.value.trim();
    if (!text) return;
    try {
      const data = await postJSON('/api/add_custom_text', { text });
      customWordInput.value = '';
      renderSentence(data.sentence_words || [], data.sentence || '');
      state.currentSentence = data.sentence || '';
      showToast(`Added "${text}"`);
    } catch (err) {
      showToast(err.message);
    }
  }

  el('btn-add-custom').addEventListener('click', addCustomWord);
  customWordInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addCustomWord();
    }
  });

  async function undoLast() {
    try {
      const data = await postJSON('/api/remove_last_word');
      renderSentence(data.sentence_words || [], data.sentence || '');
      state.currentSentence = data.sentence || '';
      showToast(data.removed ? `Removed "${data.removed}"` : 'Sentence is already empty');
    } catch (err) {
      showToast(err.message);
    }
  }

  el('btn-undo').addEventListener('click', undoLast);

  el('btn-clear').addEventListener('click', async () => {
    stopSpeech();
    try {
      await postJSON('/api/clear_sentence');
      state.currentSentence = '';
      renderSentence([], '');
      translatedTextEl.textContent = 'Build a sentence above, then press Speak.';
      translatedTextEl.className = 'translation-text empty';
      providerBadge.textContent = 'Ready';
      showError(speechError, '');
      showToast('Sentence cleared');
    } catch (err) {
      showToast(err.message);
    }
  });

  btnToggleEdit.addEventListener('click', () => {
    state.isEditing = !state.isEditing;
    btnToggleEdit.setAttribute('aria-expanded', String(state.isEditing));
    if (state.isEditing) {
      editTextarea.value = state.currentSentence;
      editPanel.classList.remove('hidden');
      editTextarea.focus();
    } else {
      editPanel.classList.add('hidden');
    }
  });

  el('btn-cancel-edit').addEventListener('click', () => {
    state.isEditing = false;
    btnToggleEdit.setAttribute('aria-expanded', 'false');
    editPanel.classList.add('hidden');
  });

  el('btn-save-edit').addEventListener('click', async () => {
    try {
      const data = await postJSON('/api/edit_sentence', { sentence: editTextarea.value });
      state.currentSentence = data.sentence || '';
      renderSentence(data.sentence_words || [], state.currentSentence);
      state.isEditing = false;
      btnToggleEdit.setAttribute('aria-expanded', 'false');
      editPanel.classList.add('hidden');
      showToast('Sentence updated');
    } catch (err) {
      showToast(err.message);
    }
  });

  // =========================
  // LANGUAGE & VOICE OUTPUT
  // =========================

  function setSelectedLanguage(lang) {
    state.selectedLanguage = lang;
    langSelect.value = lang;
    selectedLangPill.textContent = lang;
    langPills.forEach((pill) => {
      pill.classList.toggle('active', pill.dataset.lang === lang);
    });
  }

  langPills.forEach((pill) => {
    pill.addEventListener('click', () => setSelectedLanguage(pill.dataset.lang));
  });

  langSelect.addEventListener('change', () => setSelectedLanguage(langSelect.value));

  sliderSpeed.addEventListener('input', () => {
    const rate = Number(sliderSpeed.value);
    sliderSpeedVal.textContent = `${rate.toFixed(2).replace(/\.00$/, '.0')}×`;
    audioPlayer.playbackRate = rate;
  });

  async function translateCurrent() {
    const text = state.currentSentence.trim();
    if (!text) {
      showToast('Add or sign a sentence first');
      return null;
    }
    showError(speechError, '');
    providerBadge.textContent = 'Translating...';
    try {
      const data = await postJSON('/api/translate', {
        sentence: text,
        language: state.selectedLanguage,
      });
      translatedTextEl.textContent = data.translated || '—';
      translatedTextEl.className = 'translation-text';
      providerBadge.textContent = data.offline_fallback
        ? `Offline glossary (${data.language})`
        : data.provider || 'Ready';
      if (data.offline_fallback && data.error) {
        showError(speechError, data.error);
      }
      refreshSystemStatus();
      return data;
    } catch (err) {
      providerBadge.textContent = 'Unavailable';
      showError(speechError, err.message);
      refreshSystemStatus();
      return null;
    }
  }

  el('btn-translate').addEventListener('click', translateCurrent);

  function setSpeakingUI(active) {
    speakingEq.classList.toggle('hidden', !active);
  }

  function stopSpeech() {
    if (state.speakAbort) {
      state.speakAbort.abort();
      state.speakAbort = null;
    }
    audioPlayer.pause();
    audioPlayer.currentTime = 0;
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingUI(false);
  }

  function speakOfflineBrowserEnglish(text, rate = 1.0) {
    if (!('speechSynthesis' in window)) {
      return false;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-IN';
    const voices = window.speechSynthesis.getVoices();
    const enVoice = voices.find((v) => v.lang.toLowerCase().startsWith('en'));
    if (enVoice) utterance.voice = enVoice;
    utterance.rate = Math.max(0.6, Math.min(1.8, rate));
    utterance.onstart = () => setSpeakingUI(true);
    utterance.onend = () => setSpeakingUI(false);
    utterance.onerror = () => setSpeakingUI(false);
    window.speechSynthesis.speak(utterance);
    return true;
  }

  async function speakMessage(sentence, language, options = {}) {
    const text = (sentence || '').trim();
    if (!text) {
      showToast('Build a sentence first before speaking');
      return;
    }

    stopSpeech();
    showError(speechError, '');

    const speed = Number(sliderSpeed.value) || 1.0;
    const slow = speed <= 0.8;
    const controller = new AbortController();
    state.speakAbort = controller;

    providerBadge.textContent = `Generating ${language} speech...`;
    setSpeakingUI(true);

    try {
      const res = await fetch('/api/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          sentence: text,
          language,
          slow,
          revision: options.revision,
          translated_text: options.pretranslated || '',
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        // If English gTTS fails offline, seamlessly fall back to local browser speechSynthesis!
        if (language === 'English' && speakOfflineBrowserEnglish(text, speed)) {
          translatedTextEl.textContent = text;
          translatedTextEl.className = 'translation-text';
          providerBadge.textContent = 'Offline browser voice';
          state.lastSpokenSentence = text;
          state.lastSpokenLang = language;
          state.lastSpokenTranslation = text;
          showToast('Speaking with offline English voice');
          return;
        }
        throw new Error(errData.error || `Speech failed (${res.status})`);
      }

      const translatedHeader = res.headers.get('X-Translated-Text');
      const translated = translatedHeader ? decodeURIComponent(translatedHeader) : text;
      const trProvider = res.headers.get('X-Translation-Provider') || '';
      const ttsProvider = res.headers.get('X-TTS-Provider') || 'gtts';
      const offlineTr = res.headers.get('X-Translation-Offline') === '1';

      translatedTextEl.textContent = translated;
      translatedTextEl.className = 'translation-text';
      providerBadge.textContent = `${ttsProvider}${trProvider && trProvider !== 'identity' ? ' · ' + trProvider : ''}`;
      if (offlineTr) {
        showError(speechError, 'Online translation was unavailable; used built-in 27-sign offline glossary.');
      }

      state.lastSpokenSentence = text;
      state.lastSpokenLang = language;
      state.lastSpokenTranslation = translated;

      const blob = await res.blob();
      if (state.audioUrl) {
        URL.revokeObjectURL(state.audioUrl);
      }
      state.audioUrl = URL.createObjectURL(blob);
      audioPlayer.src = state.audioUrl;
      audioPlayer.playbackRate = slow ? Math.max(0.9, speed + 0.15) : speed;

      audioPlayer.onended = () => setSpeakingUI(false);
      audioPlayer.onerror = () => {
        setSpeakingUI(false);
        showError(speechError, 'Audio playback failed in the browser.');
      };
      await audioPlayer.play();
      refreshSystemStatus();
    } catch (err) {
      if (err.name === 'AbortError') return;
      setSpeakingUI(false);
      providerBadge.textContent = 'Error';
      showError(speechError, err.message);
      refreshSystemStatus();
    } finally {
      if (state.speakAbort === controller) {
        state.speakAbort = null;
      }
    }
  }

  el('btn-speak').addEventListener('click', () => {
    speakMessage(state.currentSentence, state.selectedLanguage, {
      revision: state.sentenceRevision,
    });
  });

  el('btn-repeat').addEventListener('click', () => {
    if (state.lastSpokenTranslation && state.lastSpokenLang === state.selectedLanguage) {
      speakMessage(state.lastSpokenSentence, state.lastSpokenLang, {
        pretranslated: state.lastSpokenTranslation,
      });
    } else if (state.currentSentence) {
      speakMessage(state.currentSentence, state.selectedLanguage);
    } else {
      showToast('Nothing to repeat yet');
    }
  });

  el('btn-stop-speech').addEventListener('click', () => {
    stopSpeech();
    showToast('Speech stopped');
  });

  // Accessible keyboard shortcuts (Alt+key avoids clashing with typing)
  document.addEventListener('keydown', (e) => {
    if (!e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === 's') {
      e.preventDefault();
      speakMessage(state.currentSentence, state.selectedLanguage, {
        revision: state.sentenceRevision,
      });
    } else if (key === 'r') {
      e.preventDefault();
      el('btn-repeat').click();
    } else if (key === 'x') {
      e.preventDefault();
      stopSpeech();
    } else if (key === 'z') {
      e.preventDefault();
      undoLast();
    }
  });

  // Clean up webcam handle gracefully if user closes tab
  window.addEventListener('beforeunload', () => {
    if (state.cameraRunning && navigator.sendBeacon) {
      navigator.sendBeacon('/api/stop_camera', '');
    }
  });

  // Initial load
  refreshSystemStatus();
  pollState();
})();
