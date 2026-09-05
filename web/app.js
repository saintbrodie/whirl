const els = {
  camera: document.querySelector('#camera'),
  engine: document.querySelector('#engine'),
  source: document.querySelector('#source'),
  start: document.querySelector('#start'),
  stop: document.querySelector('#stop'),
  local: document.querySelector('#local'),
  remote: document.querySelector('#remote'),
  status: document.querySelector('#status'),
  error: document.querySelector('#error'),
  processMs: document.querySelector('#processMs'),
  avgMs: document.querySelector('#avgMs'),
  frames: document.querySelector('#frames'),
  dropped: document.querySelector('#dropped'),
  activeEngine: document.querySelector('#activeEngine'),
};

let pc = null;
let localStream = null;
let sessionId = null;
let pollTimer = null;
let config = { iceServers: [] };

function setStatus(text, active = false) {
  els.status.textContent = text;
  els.status.classList.toggle('active', active);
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

async function loadConfig() {
  config = await jsonFetch('/api/config');
  const result = await jsonFetch('/api/models');
  els.engine.innerHTML = '';
  for (const model of result.models) {
    const option = document.createElement('option');
    option.value = model.name;
    option.textContent = `${model.label}${model.available ? '' : ' — model missing'}`;
    option.disabled = !model.available;
    if (model.name === 'passthrough') option.selected = true;
    els.engine.appendChild(option);
  }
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

async function applyEngineAndSource() {
  await jsonFetch(`/api/sessions/${sessionId}/engine`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: els.engine.value }),
  });

  const file = els.source.files?.[0];
  if (file) {
    const form = new FormData();
    form.append('file', file);
    await jsonFetch(`/api/sessions/${sessionId}/source`, { method: 'POST', body: form });
  }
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

async function start() {
  showError('');
  els.start.disabled = true;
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

    pc = new RTCPeerConnection({ iceServers: config.iceServers || [] });
    for (const track of localStream.getVideoTracks()) {
      pc.addTrack(track, localStream);
    }

    pc.addEventListener('track', event => {
      els.remote.srcObject = event.streams[0] || new MediaStream([event.track]);
    });
    pc.addEventListener('connectionstatechange', () => {
      setStatus(pc.connectionState, pc.connectionState === 'connected');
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
      els.activeEngine.textContent = stats.engine;
    } catch (_) {}
  }, 1000);
}

async function stop(deleteSession = true) {
  clearInterval(pollTimer);
  pollTimer = null;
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
  if (deleteSession && sessionId) {
    try { await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' }); } catch (_) {}
    sessionId = null;
  }
  setStatus('Idle');
  els.start.disabled = false;
  els.stop.disabled = true;
}

els.start.addEventListener('click', start);
els.stop.addEventListener('click', () => stop(true));
els.engine.addEventListener('change', async () => {
  if (!sessionId) return;
  try {
    await applyEngineAndSource();
  } catch (error) {
    showError(error.message || error);
  }
});
els.source.addEventListener('change', async () => {
  if (!sessionId || !els.source.files?.[0]) return;
  try {
    const form = new FormData();
    form.append('file', els.source.files[0]);
    await jsonFetch(`/api/sessions/${sessionId}/source`, { method: 'POST', body: form });
  } catch (error) {
    showError(error.message || error);
  }
});
window.addEventListener('beforeunload', () => stop(true));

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
