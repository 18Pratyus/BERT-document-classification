const API_URL = 'http://localhost:8000';

async function api(endpoint, options = {}) {
    try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 10000); // 10s timeout
        const res = await fetch(`${API_URL}${endpoint}`, { signal: controller.signal, ...options });
        clearTimeout(timer);
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Request failed');
        }
        return await res.json();
    } catch (err) {
        const msg = err.name === 'AbortError' ? 'Server not responding' : err.message;
        showToast(msg, 'error');
        throw err;
    }
}

function showToast(msg, type = '') {
    const toast = document.getElementById('toast');
    toast.textContent = msg;
    toast.className = 'toast visible ' + type;
    setTimeout(() => toast.classList.remove('visible'), 3000);
}

async function fetchStatus() {
    try {
        const status = await api('/model-status');
        document.getElementById('statusDot').classList.add('connected');
        document.getElementById('statusText').textContent = 'Connected';

        const badge = document.getElementById('modelBadge');
        if (status.is_trained) {
            badge.textContent = 'Trained';
            badge.className = 'badge trained';
        } else {
            badge.textContent = 'Not Trained';
            badge.className = 'badge untrained';
        }

        document.getElementById('totalSamples').textContent = status.training_samples;
        document.getElementById('totalLabels').textContent = status.labels.length;
    } catch (e) {
        document.getElementById('statusDot').classList.remove('connected');
        document.getElementById('statusText').textContent = 'Disconnected';
    }
}

async function fetchLabels() {
    const data = await api('/labels');
    const list = document.getElementById('labelsList');
    const select = document.getElementById('trainLabel');

    if (data.labels.length === 0) {
        list.innerHTML = '<p style="color: var(--text-secondary); font-size: 14px;">No labels yet</p>';
    } else {
        list.innerHTML = data.labels.map(l =>
            `<span class="label-tag">${l}</span>`
        ).join('');
    }

    select.innerHTML = data.labels.map(l =>
        `<option value="${l}">${l}</option>`
    ).join('');
}

async function addLabel() {
    const input = document.getElementById('newLabel');
    const label = input.value.trim();
    if (!label) return;

    await api('/labels', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: `label=${encodeURIComponent(label)}`
    });

    input.value = '';
    fetchLabels();
    showToast('Label added', 'success');
}

// Allow pressing Enter in the label input to add
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('newLabel').addEventListener('keydown', e => {
        if (e.key === 'Enter') addLabel();
    });
});

function handleFileSelect(input, uploadId) {
    const upload = document.getElementById(uploadId);
    const nameDisplay = upload.querySelector('.file-name');
    if (input.files.length > 0) {
        upload.classList.add('has-file');
        nameDisplay.textContent = input.files[0].name;
    } else {
        upload.classList.remove('has-file');
        nameDisplay.textContent = '';
    }
}

async function uploadTraining() {
    const file = document.getElementById('trainFile').files[0];
    const label = document.getElementById('trainLabel').value;

    if (!file) return showToast('Please select a file', 'error');
    if (!label) return showToast('Please add a label first', 'error');

    const loading = document.getElementById('uploadLoading');
    loading.classList.add('visible');

    const form = new FormData();
    form.append('file', file);
    form.append('label', label);

    try {
        await api('/upload-train', { method: 'POST', body: form });
        document.getElementById('trainFile').value = '';
        document.getElementById('trainFileUpload').classList.remove('has-file');
        document.getElementById('trainFileName').textContent = '';
        fetchStatus();
        fetchTrainingData();
        showToast('Training sample added', 'success');
    } finally {
        loading.classList.remove('visible');
    }
}

async function fetchTrainingData() {
    const data = await api('/training-data');
    const list = document.getElementById('trainingDataList');

    if (data.total === 0) {
        list.innerHTML = '<p style="color: var(--text-secondary); font-size: 14px;">No training data uploaded</p>';
        return;
    }

    list.innerHTML = data.samples.map(s =>
        `<div class="training-item">
            <div class="training-item-info">
                <div class="training-item-name">${s.filename}</div>
                <div class="training-item-preview">${s.text_preview}</div>
            </div>
            <span class="label-tag">${s.label}</span>
        </div>`
    ).join('');
}

async function trainModel() {
    const loading = document.getElementById('trainLoading');
    loading.classList.add('visible');

    try {
        const result = await api('/train', { method: 'POST' });
        document.getElementById('lastLoss').textContent = result.training_loss;
        fetchStatus();
        showToast('Model trained successfully!', 'success');
    } finally {
        loading.classList.remove('visible');
    }
}

async function predictFile() {
    const file = document.getElementById('predictFile').files[0];
    if (!file) return showToast('Please select a file', 'error');

    const loading = document.getElementById('predictLoading');
    loading.classList.add('visible');

    const form = new FormData();
    form.append('file', file);

    try {
        const result = await api('/predict', { method: 'POST', body: form });
        showPrediction(result);
    } finally {
        loading.classList.remove('visible');
    }
}

async function predictText() {
    const text = document.getElementById('predictText').value.trim();
    if (!text) return showToast('Please enter text', 'error');

    const loading = document.getElementById('predictLoading');
    loading.classList.add('visible');

    try {
        const result = await api('/predict-text', {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: `text=${encodeURIComponent(text)}`
        });
        showPrediction(result);
    } finally {
        loading.classList.remove('visible');
    }
}

function showPrediction(result) {
    document.getElementById('predLabel').textContent = result.predicted_label;
    document.getElementById('predConfidence').textContent = result.confidence_percent;

    const bars = document.getElementById('scoreBars');
    bars.innerHTML = Object.entries(result.all_scores)
        .sort((a, b) => b[1] - a[1])
        .map(([label, score]) =>
            `<div class="score-bar">
                <div class="score-bar-label">
                    <span>${label}</span>
                    <span>${(score * 100).toFixed(1)}%</span>
                </div>
                <div class="score-bar-track">
                    <div class="score-bar-fill" style="width: ${score * 100}%"></div>
                </div>
            </div>`
        ).join('');

    document.getElementById('resultBox').classList.add('visible');
}

async function resetAll() {
    if (!confirm('Reset all training data and model?')) return;

    await api('/reset', { method: 'DELETE' });
    document.getElementById('lastLoss').textContent = '-';
    document.getElementById('resultBox').classList.remove('visible');
    fetchStatus();
    fetchLabels();
    fetchTrainingData();
    showToast('All data reset', 'success');
}

function switchTab(tabId, btn) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.getElementById(tabId).classList.add('active');
    btn.classList.add('active');
}

// Init on load
fetchStatus();
fetchLabels();
fetchTrainingData();
