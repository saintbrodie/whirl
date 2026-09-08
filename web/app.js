const els = {
  camera: document.querySelector('#camera'),
  engine: document.querySelector('#engine'),
  engineMeta: document.querySelector('#engineMeta'),
  source: document.querySelector('#source'),
  sourceName: document.querySelector('#sourceName'),
  sourcePreview: document.querySelector('#sourcePreview'),
  sourcePreviewFrame: document.querySelector('#sourcePreviewFrame'),
  start: document.querySelector('#start'),
  stop: document.querySelector('#stop'),
  local: document.querySelector('#local'),
  remote: document.querySelector('#remote'),
  localState: document.querySelector('#localState'),
  remoteState: document.querySelector('#remoteState'),
  status: document.querySelector('#status'),
  statusDot: document.querySelector('.status-dot'),
  error: document.querySelector('#error'),
  processMs: document.querySelector('#processMs'),
  avgMs: document.querySelector('#avgMs'),
  perfBreakdown: document.querySelector('#perfBreakdown'),
  frames: document.querySelector('#frames'),
  dropped: document.querySelector('#dropped'),
  processFps: document.querySelector('#processFps'),
  outputFps: document.querySelector('#outputFps'),
  activeEngine: document.querySelector('#activeEngine'),
};

let pc = null;
let localStream = null;
let sessionId = null;
let pollTimer = null;
let sourcePreviewUrl = null;
let stopOutputFps = null;
let config = { iceServers: [] };
let models = [];

function setStatus(text, active = false) {
  els.status.textContent = text;
  els.status.classList.toggle('active', active);
  els.statusDot.classList.toggle('active', active);
}

function setPanelState(element, text, live = false) {
  element.textContent = text;
  element.classList.toggle('live', live);
}

function showError(error) {
  els.error.textContent = error ? String(error) : '';
}

async function jsonFetch(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `${response.status} ${response.statusText}`);
  return body;
}

function updateEngineMeta() {
  const model = models.find(item => item.name === els.engine.value);
  els.engineMeta.replaceChildren();
  if (!model) return;

  const family = document.createElement('div');
  const familyLabel = document.createElement('strong');
  familyLabel.textContent = 'Family: ';
  family.append(familyLabel, document.createTextNode(model.family || 'unknown'));

  const details = document.createElement('div');
  const detailParts = [];
  if (model.input_size) detailParts.push(`${model.input_size}×${model.input_size}`);
  if (model.license) detailParts.push(model.license);
  if (!model.available) detailParts.push('model file missing');
  details.textContent = detailParts.join(' · ') || 'Transport test mode';

  els.engineMeta.append(family, details);
}

async function loadConfig() {
  config = await jsonFetch('/api/config');
  const result = await jsonFetch('/api/models');
  models = result.models || [];
  els.engine.innerHTML = '';

  for (const model of models) {
    const option = document.createElement('option');
    option.value = model.name;
    option.textContent = `${model.label}${model.available ? '' : ' — model missing'}`;
    option.disabled = !model.available;
    if (model.name === 'passthrough') option.selected = true;
    els.engine.appendChild(option);
  }

  updateEngineMeta();
}

async function enumerateCameras() {
  try {
    const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    probe.getTracks().forEach(track => track.stop());
  } catch (error) {
    throw new Error(`Camera permission failed: ${error.message}`);
  }

  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter(device => device.kind === 'videoinput');
  els.camera.innerHTML = '';

  cameras.forEach((device, index) => {
    const option = document.createElement('option');
    option.value = device.deviceId;
    option.textContent = device.label || `Camera ${index + 1}`;
    els.camera.appendChild(option);
  });
}

async function ensureSession() {
  if (sessionId) return sessionId;
  const session = await jsonFetch('/api/sessions', { method: 'POST' });
  sessionId = session.id;
  return sessionId;
}

async function uploadSource() {
  const file = els.source.files?.[0];
  if (!file || !sessionId) return;
  const form = new FormData();
  form.append('file', file);
  await jsonFetch(`/api/sessions/${sessionId}/source`, { method: 'POST', body: form });
}

async function applyEngineAndSource() {
  await jsonFetch(`/api/sessions/${sessionId}/engine`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: els.engine.value }),
  });
  await uploadSource();
}

function waitForIceGathering(peer) {
  if (peer.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise(resolve => {
    const check = () => {
      if (peer.iceGatheringState === 'complete') {
        peer.removeEventListener('icegatheringstatechange', check);
        resolve();
      }
    };
    peer.addEventListener('icegatheringstatechange', check);
  });
}

function trackOutputFps(video, output) {
  let stopped = false;
  let frames = 0;
  let windowStart = performance.now();
  let intervalId = null;

  const publish = now => {
    const elapsed = now - windowStart;
    if (elapsed < 1000) return;
    const fps = elapsed > 0 ? (frames * 1000) / elapsed : 0;
    output.textContent = fps.toFixed(1);
    frames = 0;
    windowStart = now;
  };

  if (typeof video.requestVideoFrameCallback === 'function') {
    const onFrame = now => {
      if (stopped) return;
      frames += 1;
      publish(now);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  } else if (typeof video.getVideoPlaybackQuality === 'function') {
    let previousFrames = video.getVideoPlaybackQuality().totalVideoFrames;
    intervalId = setInterval(() => {
      if (stopped) return;
      const quality = video.getVideoPlaybackQuality();
      const now = performance.now();
      frames += Math.max(0, quality.totalVideoFrames - previousFrames);
      previousFrames = quality.totalVideoFrames;
      publish(now);
    }, 250);
  } else {
    output.textContent = 'n/a';
  }

  return () => {
    stopped = true;
    if (intervalId) clearInterval(intervalId);
  };
}

async function start() {
  showError('');
  els.start.disabled = true;
  setStatus('Starting');

  try {
    await ensureSession();
    await applyEngineAndSource();

    const video = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    };
    if (els.camera.value) video.deviceId = { exact: els.camera.value };

    localStream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    els.local.srcObject = localStream;
    setPanelState(els.localState, 'Live', true);

    pc = new RTCPeerConnection({ iceServers: config.iceServers || [] });
    for (const track of localStream.getVideoTracks()) {
      pc.addTrack(track, localStream);
    }

    pc.addEventListener('track', event => {
      els.remote.srcObject = event.streams[0] || new MediaStream([event.track]);
      setPanelState(els.remoteState, 'Live', true);
      if (stopOutputFps) stopOutputFps();
      els.outputFps.textContent = '—';
      stopOutputFps = trackOutputFps(els.remote, els.outputFps);
    });

    pc.addEventListener('connectionstatechange', () => {
      const connected = pc?.connectionState === 'connected';
      setStatus(pc?.connectionState || 'Idle', connected);
      if (!connected && pc?.connectionState !== 'connecting') {
        setPanelState(els.remoteState, 'Waiting');
      }
    });

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await waitForIceGathering(pc);

    const answer = await jsonFetch(`/api/sessions/${sessionId}/offer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
    });
    await pc.setRemoteDescription(answer);

    els.stop.disabled = false;
    startStats();
  } catch (error) {
    showError(error.message || error);
    els.start.disabled = false;
    await stop(false);
  }
}

function startStats() {
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    if (!sessionId) return;
    try {
      const stats = await jsonFetch(`/api/sessions/${sessionId}/stats`);
      els.processMs.textContent = `${stats.process_ms} ms`;
      els.avgMs.textContent = `${stats.avg_process_ms} ms`;
      els.frames.textContent = stats.frames_processed;
      els.dropped.textContent = stats.frames_dropped;
      els.processFps.textContent = Number(stats.processed_fps || 0).toFixed(1);
      const perf = [];
      if (stats.target_mode === 'detect') perf.push(`detect ${Number(stats.detect_ms || 0).toFixed(1)} ms`);
      if (stats.target_mode === 'track') perf.push(`track ${Number(stats.track_ms || 0).toFixed(1)} ms`);
      if (Number(stats.swap_ms || 0) > 0) perf.push(`swap ${Number(stats.swap_ms).toFixed(1)} ms`);
      if (Number(stats.composite_ms || 0) > 0) perf.push(`comp ${Number(stats.composite_ms).toFixed(1)} ms`);
      els.perfBreakdown.textContent = perf.join(' · ') || 'process time';
      els.activeEngine.textContent = stats.engine;
    } catch (_) {
      // Keep the last good metrics on screen if one poll fails.
    }
  }, 1000);
}

async function stop(deleteSession = true) {
  clearInterval(pollTimer);
  pollTimer = null;

  if (stopOutputFps) {
    stopOutputFps();
    stopOutputFps = null;
  }

  if (pc) {
    pc.close();
    pc = null;
  }

  if (localStream) {
    localStream.getTracks().forEach(track => track.stop());
    localStream = null;
  }

  els.local.srcObject = null;
  els.remote.srcObject = null;
  els.outputFps.textContent = '—';
  els.processFps.textContent = '—';
  els.perfBreakdown.textContent = 'process time';
  setPanelState(els.localState, 'Waiting');
  setPanelState(els.remoteState, 'Waiting');

  if (deleteSession && sessionId) {
    try {
      await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
    } catch (_) {
      // The session may already be gone if the server disconnected.
    }
    sessionId = null;
  }

  setStatus('Idle');
  els.start.disabled = false;
  els.stop.disabled = true;
}

function showSourcePreview() {
  const file = els.source.files?.[0];
  if (!file) {
    els.sourceName.textContent = 'No source selected';
    els.sourcePreviewFrame.classList.remove('has-image');
    els.sourcePreview.removeAttribute('src');
    return;
  }

  if (sourcePreviewUrl) URL.revokeObjectURL(sourcePreviewUrl);
  sourcePreviewUrl = URL.createObjectURL(file);
  els.sourcePreview.src = sourcePreviewUrl;
  els.sourcePreviewFrame.classList.add('has-image');
  els.sourceName.textContent = file.name;
}

els.start.addEventListener('click', start);
els.stop.addEventListener('click', () => stop(true));
els.engine.addEventListener('change', async () => {
  updateEngineMeta();
  if (!sessionId) return;
  try {
    await applyEngineAndSource();
  } catch (error) {
    showError(error.message || error);
  }
});
els.source.addEventListener('change', async () => {
  showSourcePreview();
  if (!sessionId || !els.source.files?.[0]) return;
  try {
    await uploadSource();
  } catch (error) {
    showError(error.message || error);
  }
});
window.addEventListener('beforeunload', () => {
  if (sourcePreviewUrl) URL.revokeObjectURL(sourcePreviewUrl);
  stop(true);
});

(async () => {
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera capture unavailable. Use HTTPS or localhost in a supported browser.');
    }
    await loadConfig();
    await enumerateCameras();
  } catch (error) {
    showError(error.message || error);
  }
})();
