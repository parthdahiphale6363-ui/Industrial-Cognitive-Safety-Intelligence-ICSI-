/**
 * static/admin_incidents.js — Admin Incidents Review & Feedback Panel
 *
 * Provides incident narration display, human confirmation / false-alarm labeling,
 * and review queue management. Panel is protected by X-Admin-Token.
 */

(function () {
    const ADMIN_TOKEN_KEY = 'icsi_admin_token';
    let adminToken = localStorage.getItem(ADMIN_TOKEN_KEY) || 'admin123';
    let recentIncidents = [];

    function getAdminToken() {
        return adminToken || localStorage.getItem(ADMIN_TOKEN_KEY) || '';
    }

    function setAdminToken(token) {
        adminToken = token ? token.trim() : '';
        if (adminToken) {
            localStorage.setItem(ADMIN_TOKEN_KEY, adminToken);
        } else {
            localStorage.removeItem(ADMIN_TOKEN_KEY);
        }
        updateAdminVisibility();
    }

    function updateAdminVisibility() {
        const panel = document.getElementById('admin-incidents-panel');
        const loginSection = document.getElementById('admin-token-input-section');
        const contentSection = document.getElementById('admin-incidents-content');
        if (!panel) return;

        if (getAdminToken()) {
            if (loginSection) loginSection.style.display = 'none';
            if (contentSection) contentSection.style.display = 'block';
            loadReviewQueue();
        } else {
            if (loginSection) loginSection.style.display = 'block';
            if (contentSection) contentSection.style.display = 'none';
        }
    }

    async function submitFeedback(incidentId, label) {
        const token = getAdminToken();
        if (!token) {
            alert('Admin token required.');
            return;
        }

        try {
            const res = await fetch(`/api/incidents/${encodeURIComponent(incidentId)}/feedback`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Admin-Token': token,
                },
                body: JSON.stringify({ label: label }),
            });

            if (res.ok) {
                // Visual feedback on card
                const card = document.getElementById(`incident-card-${incidentId}`);
                if (card) {
                    const badge = label === 'confirmed'
                        ? '<span class="pill-badge pill-green">✓ Confirmed</span>'
                        : '<span class="pill-badge pill-red">✗ False Alarm</span>';
                    const actionsEl = card.querySelector('.incident-actions');
                    if (actionsEl) actionsEl.innerHTML = badge;
                }
            } else if (res.status === 401) {
                alert('Invalid Admin Token');
                setAdminToken('');
            } else {
                const err = await res.json().catch(() => ({}));
                alert(`Feedback failed: ${err.detail || res.statusText}`);
            }
        } catch (e) {
            console.error('Feedback submission error:', e);
        }
    }

    async function loadReviewQueue() {
        const token = getAdminToken();
        if (!token) return;

        try {
            const res = await fetch('/api/incidents/review', {
                headers: { 'X-Admin-Token': token },
            });
            if (res.ok) {
                const data = await res.json();
                renderReviewQueue(data.items || []);
            }
        } catch (e) {
            console.warn('Failed to load review queue:', e);
        }
    }

    function renderReviewQueue(items) {
        const listEl = document.getElementById('admin-review-list');
        if (!listEl) return;

        if (items.length === 0) {
            listEl.innerHTML = '<div style="color:var(--text-muted); font-size:12px; padding:8px 0;">No items pending review.</div>';
            return;
        }

        listEl.innerHTML = items.map(item => `
            <div style="background:rgba(255,255,255,0.03); border:1px solid var(--border); border-radius:6px; padding:10px; margin-bottom:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <span style="font-weight:600; font-size:12px; color:var(--text);">${escapeHtml(item.incident_id)}</span>
                    <span class="pill-badge pill-red">${escapeHtml(item.label)}</span>
                </div>
                <div style="font-size:11px; color:var(--text-muted);">
                    Zone: ${escapeHtml(item.zone || 'N/A')} | Recorded: ${new Date(item.timestamp * 1000).toLocaleTimeString()}
                </div>
            </div>
        `).join('');
    }

    function addLiveIncident(incident) {
        if (!incident || !incident.incident_id) return;
        const container = document.getElementById('admin-live-incidents-list');
        if (!container) return;

        // Prepend new incident card
        const cardId = `incident-card-${incident.incident_id}`;
        if (document.getElementById(cardId)) return; // Avoid duplicates

        const narration = incident.narration?.text || incident.description || 'Incident detected.';
        const sevClass = incident.severity_level === 3 ? 'pill-red' : (incident.severity_level === 2 ? 'pill-orange' : 'pill-yellow');
        const aiVerdict = incident.ai_verdict
            ? `<span class="pill-badge ${incident.ai_verdict === 'confirmed' ? 'pill-green' : 'pill-yellow'}">AI: ${incident.ai_verdict}</span>`
            : '';
        const aiDesc = incident.ai_description
            ? `<div style="font-size:11px; color:var(--primary); margin-top:4px; font-style:italic;">AI description (may contain errors): ${escapeHtml(incident.ai_description)}</div>`
            : '';

        const cardHtml = `
            <div id="${cardId}" style="background:rgba(255,255,255,0.03); border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <div>
                        <span class="pill-badge ${sevClass}">${escapeHtml(incident.severity || 'ALERT')}</span>
                        <span style="font-weight:600; font-size:13px; margin-left:6px; color:var(--text);">${escapeHtml(incident.worker_id || 'Worker')}</span>
                        <span style="font-size:11px; color:var(--text-muted); margin-left:6px;">${escapeHtml(incident.zone || '')}</span>
                    </div>
                    <div>${aiVerdict}</div>
                </div>
                <div style="font-size:12px; color:var(--text); line-height:1.4; margin-bottom:6px;">
                    ${escapeHtml(narration)}
                </div>
                ${aiDesc}
                <div class="incident-actions" style="margin-top:8px; display:flex; gap:8px;">
                    <button class="btn btn-sm btn-primary" onclick="window.ICSIAdmin.submitFeedback('${incident.incident_id}', 'confirmed')" style="padding:3px 10px; font-size:11px;">
                        ✓ Confirm
                    </button>
                    <button class="btn btn-sm btn-secondary" onclick="window.ICSIAdmin.submitFeedback('${incident.incident_id}', 'false_alarm')" style="padding:3px 10px; font-size:11px;">
                        ✗ False Alarm
                    </button>
                </div>
            </div>
        `;

        container.insertAdjacentHTML('afterbegin', cardHtml);

        // Keep at most 20 cards
        while (container.children.length > 20) {
            container.removeChild(container.lastChild);
        }
    }

    function escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    }

    // Expose admin API globally
    window.ICSIAdmin = {
        setToken: setAdminToken,
        submitFeedback: submitFeedback,
        addIncident: addLiveIncident,
        refresh: loadReviewQueue,
    };

    // Wire up UI on DOM ready
    document.addEventListener('DOMContentLoaded', () => {
        const tokenInput = document.getElementById('admin-token-input');
        const tokenBtn = document.getElementById('admin-token-submit-btn');
        const tokenClear = document.getElementById('admin-token-clear-btn');

        if (tokenBtn && tokenInput) {
            tokenBtn.addEventListener('click', () => {
                setAdminToken(tokenInput.value);
            });
        }
        if (tokenClear) {
            tokenClear.addEventListener('click', () => {
                setAdminToken('');
                if (tokenInput) tokenInput.value = '';
            });
        }

        updateAdminVisibility();
    });
})();

