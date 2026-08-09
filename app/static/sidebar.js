// Shared sidebar for dashboard.html and review.html - fetches /jobs and
// renders nav + a "Recent" job list into a `<div id="sidebar"></div>` host.

function titleCase(s) { return String(s || "").replace(/\b\w/g, c => c.toUpperCase()); }

function escSidebar(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}

async function mountSidebar(activeJobId) {
  const host = document.getElementById("sidebar");
  if (!host) return;

  const isHome = location.pathname === "/review" || location.pathname === "/";
  const isNewRun = location.pathname === "/studio";

  let jobs = [];
  try {
    const r = await fetch("/jobs");
    jobs = r.ok ? await r.json() : [];
  } catch (e) {
    jobs = [];
  }

  const recentItems = jobs.slice(0, 12).map(j => {
    const active = j.job_id === activeJobId ? "active" : "";
    const label = `${j.video_filename || j.job_id}`;
    const sub = `${j.target_language_name || j.target_language_code || ""} - ${titleCase(j.status)}`;
    return `
      <a class="sidebar-job ${active}" href="/review/${encodeURIComponent(j.job_id)}" title="${escSidebar(j.job_id)}">
        ${escSidebar(label)}
        <span class="job-meta">${escSidebar(sub)}</span>
      </a>`;
  }).join("");

  host.innerHTML = `
    <a class="brand brand-link" href="/review">audio</a>

    <a class="sidebar-new-btn" href="/studio">+ New Run</a>

    <div class="sidebar-section">
      <a class="sidebar-link ${isHome ? "active" : ""}" href="/review">
        <span>Home</span>
      </a>
      <a class="sidebar-link ${isNewRun ? "active" : ""}" href="/studio">
        <span>New Run</span>
      </a>
    </div>

    <div class="sidebar-section" style="flex:1; overflow-y:auto;">
      <div class="label">Recent (${jobs.length})</div>
      ${recentItems || '<div style="font-size:12px; color:var(--text-faint); padding:4px 10px;">No runs yet</div>'}
    </div>

    <div class="sidebar-section">
      <a class="sidebar-link" id="sidebar-logout" href="#">
        <span>Log out</span>
      </a>
    </div>
  `;

  const logoutLink = document.getElementById("sidebar-logout");
  if (logoutLink) logoutLink.addEventListener("click", async (e) => {
    e.preventDefault();
    try { await fetch("/auth/logout", { method: "POST" }); } catch (err) {}
    location.href = "/";
  });
}
