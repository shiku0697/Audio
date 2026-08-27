// Shared sidebar for dashboard.html - fetches /jobs and renders nav + a
// "Recent" job list (each with an Edit/Delete menu) into a `<div id="sidebar"></div>` host.

function titleCase(s) { return String(s || "").replace(/\b\w/g, c => c.toUpperCase()); }

function escSidebar(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}

const SIDEBAR_THUMB_COLORS = [
  "linear-gradient(135deg,#ffd60a,#ff9f0a)",
  "linear-gradient(135deg,#30d158,#0a7a3c)",
  "linear-gradient(135deg,#ff375f,#a8123a)",
  "linear-gradient(135deg,#5e5ce6,#2e2b8f)",
];
function sidebarThumbGradient(jobId) {
  let hash = 0;
  for (let i = 0; i < jobId.length; i++) hash = (hash * 31 + jobId.charCodeAt(i)) >>> 0;
  return SIDEBAR_THUMB_COLORS[hash % SIDEBAR_THUMB_COLORS.length];
}

const HOME_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11l9-8 9 8M5 10v10h14V10"/></svg>';
const TRASH_NAV_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0-1 14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2L4 6"/></svg>';
const LOGOUT_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/></svg>';
const DOTS_ICON = '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="1.8"/><circle cx="12" cy="12" r="1.8"/><circle cx="19" cy="12" r="1.8"/></svg>';
const EDIT_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg>';
const TRASH_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0-1 14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2L4 6"/></svg>';

async function mountSidebar(activeJobId) {
  const host = document.getElementById("sidebar");
  if (!host) return;

  const isHome = location.pathname === "/review" || location.pathname === "/";
  const isTrash = location.pathname === "/trash";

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
    const sub = `${j.target_language_name || j.target_language_code || ""} · ${titleCase(j.status)}`;
    const initial = label.trim()[0]?.toUpperCase() || "?";
    return `
      <div class="sidebar-job ${active}" data-job-id="${escSidebar(j.job_id)}">
        <a class="job-swatch" href="/review/${encodeURIComponent(j.job_id)}" style="background:${sidebarThumbGradient(j.job_id)}; text-decoration:none;">${escSidebar(initial)}</a>
        <a class="job-info" href="/review/${encodeURIComponent(j.job_id)}" style="text-decoration:none; color:inherit;" title="${escSidebar(j.job_id)}">
          <span class="job-title">${escSidebar(label)}</span>
          <span class="job-meta">${escSidebar(sub)}</span>
        </a>
        <button type="button" class="job-menu-btn" aria-label="Job options">${DOTS_ICON}</button>
        <div class="job-menu-popover">
          <button type="button" class="job-menu-item edit-item">${EDIT_ICON}Edit</button>
          <button type="button" class="job-menu-item danger delete-item">${TRASH_ICON}Delete</button>
        </div>
      </div>`;
  }).join("");

  host.innerHTML = `
    <a class="brand brand-link" href="/review">audio</a>

    <a class="sidebar-new-btn" href="/studio">+ New</a>

    <div class="sidebar-box">
      <a class="sidebar-link ${isHome ? "active" : ""}" href="/review">
        <span class="link-icon">${HOME_ICON}</span>
        <span>Home</span>
        <svg class="chev-right" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>
      </a>
      <a class="sidebar-link ${isTrash ? "active" : ""}" href="/trash">
        <span class="link-icon">${TRASH_NAV_ICON}</span>
        <span>Recently Deleted</span>
        <svg class="chev-right" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>
      </a>
    </div>

    <div class="sidebar-section" style="flex:1; overflow-y:auto;">
      <div class="label">Recent (${jobs.length})</div>
      ${recentItems
        ? `<div class="sidebar-box">${recentItems}</div>`
        : '<div style="font-size:12px; color:var(--label-3); padding:4px 2px;">No runs yet</div>'}
    </div>

    <div class="sidebar-box">
      <a class="sidebar-link" id="sidebar-logout" href="#">
        <span class="link-icon">${LOGOUT_ICON}</span>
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

  // ---- per-job overflow menu: Edit / Delete -----------------------------
  function closeAllPopovers(except) {
    host.querySelectorAll(".job-menu-popover.open").forEach(p => {
      if (p !== except) { p.classList.remove("open"); p.innerHTML = p.dataset.defaultHtml || p.innerHTML; }
    });
  }

  host.querySelectorAll(".sidebar-job").forEach(row => {
    const jobId = row.getAttribute("data-job-id");
    const menuBtn = row.querySelector(".job-menu-btn");
    const popover = row.querySelector(".job-menu-popover");
    popover.dataset.defaultHtml = popover.innerHTML;

    menuBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const willOpen = !popover.classList.contains("open");
      closeAllPopovers();
      if (willOpen) popover.classList.add("open");
    });

    popover.querySelector(".edit-item").addEventListener("click", (e) => {
      e.stopPropagation();
      location.href = `/review/${encodeURIComponent(jobId)}`;
    });

    popover.querySelector(".delete-item").addEventListener("click", (e) => {
      e.stopPropagation();
      popover.innerHTML = `
        <div class="job-confirm">
          <div class="jc-text">Delete this job? It moves to Recently Deleted for 30 days before it's gone for good.</div>
          <div class="jc-row">
            <button type="button" class="jc-cancel">Cancel</button>
            <button type="button" class="jc-delete">Delete</button>
          </div>
        </div>`;
      popover.querySelector(".jc-cancel").addEventListener("click", (ev) => {
        ev.stopPropagation();
        popover.classList.remove("open");
        popover.innerHTML = popover.dataset.defaultHtml;
      });
      popover.querySelector(".jc-delete").addEventListener("click", async (ev) => {
        ev.stopPropagation();
        try {
          const r = await fetch(`/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
          if (!r.ok) throw new Error("delete failed");
          row.remove();
        } catch (err) {
          popover.innerHTML = '<div class="job-confirm"><div class="jc-text">Could not delete this job.</div></div>';
        }
      });
    });
  });

  document.addEventListener("click", () => closeAllPopovers());
}
