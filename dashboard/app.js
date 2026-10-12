document.addEventListener("DOMContentLoaded", () => {
    // Load feature flags on boot
    fetch("/api/features")
        .then(r => r.json())
        .then(flags => {
            document.querySelectorAll("[data-feature]").forEach(el => {
                const featureName = el.getAttribute("data-feature");
                // If flag exists and is disabled, hide the section
                if (flags[featureName] && flags[featureName].enabled === false) {
                    el.style.display = "none";
                }
            });
        })
        .catch(err => console.error("Error fetching feature flags:", err));

    // 1. Process Video
    const btnVideo = document.getElementById("btn-process-video");
    const videoStatus = document.getElementById("video-status");
    btnVideo.addEventListener("click", () => {
        const path = document.getElementById("video-path").value;
        if (!path) return;
        
        btnVideo.disabled = true;
        videoStatus.innerText = "Processing (this may take a while)...";
        
        fetch(`/api/process_video?path=${encodeURIComponent(path)}`, { method: "POST" })
            .then(r => r.json())
            .then(data => {
                videoStatus.innerText = data.status === "SUCCESS" ? "Processing complete!" : `Error: ${data.detail || 'Failed'}`;
            })
            .catch(err => {
                videoStatus.innerText = "Request failed.";
                console.error(err);
            })
            .finally(() => btnVideo.disabled = false);
    });

    // 2. Load Events
    const btnEvents = document.getElementById("btn-load-events");
    const eventList = document.getElementById("event-list");
    btnEvents.addEventListener("click", () => {
        btnEvents.disabled = true;
        eventList.innerHTML = "<li>Loading...</li>";
        
        fetch("/api/events/events")
            .then(r => r.json())
            .then(data => {
                eventList.innerHTML = "";
                const events = data.events || [];
                if (events.length === 0) {
                    eventList.innerHTML = "<li>No events found.</li>";
                    return;
                }
                events.forEach(ev => {
                    const li = document.createElement("li");
                    li.innerHTML = `<strong>${ev.event_type}</strong> - ${ev.id}<br><small>${ev.description}</small>`;
                    eventList.appendChild(li);
                });
            })
            .catch(err => {
                eventList.innerHTML = "<li>Error loading events.</li>";
                console.error(err);
            })
            .finally(() => btnEvents.disabled = false);
    });

    // 3. Test Rule
    const btnRule = document.getElementById("btn-test-rule");
    const ruleResult = document.getElementById("rule-result");
    btnRule.addEventListener("click", () => {
        const ruleText = document.getElementById("rule-input").value;
        if (!ruleText) return;
        
        btnRule.disabled = true;
        ruleResult.innerText = "Compiling and backtesting...";
        
        // Phase 4 requires compile first, then backtest
        fetch("/api/rules/compile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: "DashboardRule", natural_language: ruleText })
        })
        .then(r => r.json())
        .then(compileData => {
            if (compileData.status !== "SUCCESS") throw new Error("Compilation failed");
            return fetch("/api/rules/backtest", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ rule_id: compileData.rule.id })
            });
        })
        .then(r => r.json())
        .then(data => {
            ruleResult.innerText = JSON.stringify(data.metrics || data, null, 2);
        })
        .catch(err => {
            ruleResult.innerText = `Error: ${err.message}`;
        })
        .finally(() => btnRule.disabled = false);
    });

    // 4. Run Investigation
    const btnInvestigate = document.getElementById("btn-investigate");
    const invResult = document.getElementById("investigate-result");
    btnInvestigate.addEventListener("click", () => {
        const eventId = document.getElementById("investigate-id").value;
        if (!eventId) return;
        
        btnInvestigate.disabled = true;
        invResult.innerText = "Investigating (LLM thinking)...";
        
        // This is from Phase 5 investigator
        fetch("/api/v1/investigator/investigate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ event_id: eventId, incident_type: "UNKNOWN", incident_description: "Automated investigation from dashboard." })
        })
        .then(r => r.json())
        .then(data => {
            if (data.report) {
                invResult.innerText = data.report;
            } else {
                invResult.innerText = JSON.stringify(data, null, 2);
            }
        })
        .catch(err => {
            invResult.innerText = `Error: ${err.message}`;
            console.error(err);
        })
        .finally(() => btnInvestigate.disabled = false);
    });
});
