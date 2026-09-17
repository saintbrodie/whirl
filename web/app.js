const els = {
  camera: document.querySelector('#camera'),
  engine: document.querySelector('#engine'),
  engineMeta: document.querySelector('#engineMeta'),
  source: document.querySelector('#source'),
  sourceName: document.querySelector('#sourceName'),
  sourcePreview: document.querySelector('#sourcePreview'),
  sourcePreviewFrame: document.querySelector('#sourcePreviewFrame'),
  audioMode: document.querySelector('#audioMode'),
  audioMeta: document.querySelector('#audioMeta'),
  remoteAudio: document.querySelector('#remoteAudio'),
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
let config = { iceServers: [] };
let models = [];
let inboundVideoSample = null;

function setStatus(text, active = false) {
  els.status.textContent = text;
  els.status.classList.toggle('active', active);
  els.statusDot.classList.toggle('active', active);
}

function setPanelState(element, text, live = false) {
  element.textContent = text;
  element.classList.toggle('live', live);
}

function setAudioState(text) {
  els.audioMeta.replaceChildren();
  const status = document.createElement('div');
  const label = document.createElement('strong');
  label.textContent = 'Status: ';
  status.append(label, document.createTextNode(text));

  const details = document.createElement('div');
  details.textContent = 'WebRTC microphone round trip · MeanVC2 next';
  els.audioMeta.append(status, details);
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

function describeProcess(stats) {
  const parts = [];
  if (stats.target_mode === 'detect' && Number(stats.detect_ms) > 0) {
    parts.push(`detect ${Number(stats.detect_ms).toFixed(1)} ms`);
  } else if (stats.target_mode === 'track' && Number(stats.track_ms) > 0) {
    parts.push(`track ${Number(stats.track_ms).toFixed(1)} ms`);
  } else if (stats.target_mode && stats.target_mode !== '—') {
    parts.push(stats.target_mode);
  }
  if (Number(stats.swap_ms) > 0) parts.push(`swap ${Number(stats.swap_ms).toFixed(1)} ms`);
  if (Number(stats.composite_ms) > 0) parts.push(`comp ${Number(stats.composite_ms).toFixed(1)} ms`);
  return parts.join(' · ') || 'process time';
}

async function readReturnFps(peer) {
  if (!peer) return null;
  const reports = await peer.getStats();
  let inbound = null;

  reports.forEach(report => {
    const isVideo = report.kind === 'video' || report.mediaType === 'video';
    if (report.type === 'inbound-rtp' && !report.isRemote && isVideo) inbound = report;
  });

  if (!inbound) return null;

  if (Number.isFinite(inbound.framesPerSecond) && inbound.framesPerSecond >= 0) {
    inboundVideoSample = {
      framesDecoded: Number(inbound.framesDecoded || 0),
      timestamp: Number(inbound.timestamp || performance.now()),
    };
    return Number(inbound.framesPerSecond);
  }

  const framesDecoded = Number(inbound.framesDecoded);
  const timestamp = Number(inbound.timestamp);
  if (!Number.isFinite(framesDecoded) || !Number.isFinite(timestamp)) return null;

  let fps = null;
  if (inboundVideoSample) {
    const frameDelta = framesDecoded - inboundVideoSample.framesDecoded;
    const timeDeltaMs = timestamp - inboundVideoSample.timestamp;
    if (frameDelta >= 0 && timeDeltaMs > 0) fps = (frameDelta * 1000) / timeDeltaMs;
  }

  inboundVideoSample = { framesDecoded, timestamp };
  return fps;
}

function markRemoteLive() {
  if (els.remote.srcObject) setPanelState(els.remoteState, 'Live', true);
}

function markRemoteWaiting() {
  if (pc && ['failed', 'closed'].includes(pc.connectionState)) {
    setPanelState(els.remoteState, 'Offline');
    return;
  }
  setPanelState(els.remoteState, 'Waiting');
}

function audioConstraints() {
  if (els.audioMode.value !== 'passthrough') return false;
  return {
    channelCount: { ideal: 1 },
    sampleRate: { ideal: 48000 },
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  };
}

async function start() {
  showError('');
  els.start.disabled = true;
  els.audioMode.disabled = true;
  setStatus('Starting');
  inboundVideoSample = null;

  try {
    await ensureSession();
    await applyEngineAndSource();

    const video = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    };
    if (els.camera.value) video.deviceId = { exact: els.camera.value };

    localStream = await navigator.mediaDevices.getUserMedia({
      video,
      audio: audioConstraints(),
    });
    els.local.srcObject = localStream;
    setPanelState(els.localState, 'Live', true);
    if (els.audioMode.value === 'passthrough') setAudioState('Connecting');

    pc = new RTCPeerConnection({ iceServers: config.iceServers || [] });
    for (const track of localStream.getTracks()) {
      pc.addTrack(track, localStream);
    }

    pc.addEventListener('track', event => {
      const remoteTrack = event.track;

      if (remoteTrack.kind === 'video') {
        els.remote.srcObject = new MediaStream([remoteTrack]);
        remoteTrack.addEventListener('unmute', markRemoteLive);
        remoteTrack.addEventListener('mute', markRemoteWaiting);
        remoteTrack.addEventListener('ended', () => setPanelState(els.remoteState, 'Ended'));
        els.remote.play().catch(() => {});
        return;
      }

      if (remoteTrack.kind === 'audio') {
        els.remoteAudio.srcObject = new MediaStream([remoteTrack]);
        remoteTrack.addEventListener('unmute', () => setAudioState('Live'));
        remoteTrack.addEventListener('mute', () => setAudioState('Waiting'));
        remoteTrack.addEventListener('ended', () => setAudioState('Ended'));
        els.remoteAudio.play()
          .then(() => setAudioState('Live'))
          .catch(() => setAudioState('Playback blocked — click the page to allow audio'));
      }
    });

    pc.addEventListener('connectionstatechange', () => {
      const state = pc?.connectionState || 'closed';
      setStatus(state, state === 'connected');
      if (state === 'failed' || state === 'closed') {
        setPanelState(els.remoteState, 'Offline');
        if (els.audioMode.value === 'passthrough') setAudioState('Offline');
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
      const [stats, returnFps] = await Promise.all([
        jsonFetch(`/api/sessions/${sessionId}/stats`),
        readReturnFps(pc).catch(() => null),
      ]);

      els.processMs.textContent = `${stats.process_ms} ms`;
      els.avgMs.textContent = `${stats.avg_process_ms} ms`;
      els.frames.textContent = stats.frames_processed;
      els.dropped.textContent = stats.frames_dropped;
      els.processFps.textContent = Number(stats.processed_fps || 0).toFixed(1);
      els.perfBreakdown.textContent = describeProcess(stats);
      els.activeEngine.textContent = stats.engine;

      if (Number.isFinite(returnFps)) {
        els.outputFps.textContent = returnFps.toFixed(1);
        if (returnFps > 0) markRemoteLive();
      }
    } catch (_) {
      // Keep the last good metrics on screen if one poll fails.
    }
  }, 1000);
}

async function stop(deleteSession = true) {
  clearInterval(pollTimer);
  pollTimer = null;
  inboundVideoSample = null;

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
  els.remoteAudio.srcObject = null;
  els.outputFps.textContent = '—';
  els.processFps.textContent = '—';
  els.perfBreakdown.textContent = 'process time';
  setPanelState(els.localState, 'Waiting');
  setPanelState(els.remoteState, 'Waiting');
  setAudioState(els.audioMode.value === 'passthrough' ? 'Ready' : 'Off');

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
  els.audioMode.disabled = false;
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

els.remote.addEventListener('playing', markRemoteLive);
els.remote.addEventListener('loadeddata', markRemoteLive);
els.remote.addEventListener('waiting', markRemoteWaiting);
els.remote.addEventListener('stalled', markRemoteWaiting);
els.remote.addEventListener('emptied', markRemoteWaiting);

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
els.audioMode.addEventListener('change', () => {
  setAudioState(els.audioMode.value === 'passthrough' ? 'Ready' : 'Off');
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
    setAudioState('Off');
  } catch (error) {
    showError(error.message || error);
  }
})();
