export const LOGIN_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FrontFinder AI — Sign In</title>
  <style>
    :root {
      --bg: #0b1220;
      --card: #111b2e;
      --border: #233352;
      --text: #e6eefc;
      --muted: #8ea2c7;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --err: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at 20% 20%, #152440 0%, #0b1220 55%, #070c16 100%);
      color: var(--text);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    .card {
      width: 100%;
      max-width: 440px;
      background: rgba(17, 27, 46, 0.92);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 32px 28px 24px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }
    .logo {
      width: 42px;
      height: 42px;
      border-radius: 10px;
      background: linear-gradient(135deg, #0284c7, #6366f1);
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 18px;
      color: #fff;
      letter-spacing: -0.5px;
      flex-shrink: 0;
    }
    h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .sub {
      margin: 4px 0 22px;
      color: var(--muted);
      font-size: 13.5px;
      line-height: 1.5;
    }
    label {
      display: block;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .input-wrap {
      position: relative;
      margin-bottom: 16px;
    }
    input[type="password"], input[type="text"] {
      width: 100%;
      padding: 12px 44px 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #09101d;
      color: var(--text);
      font-size: 15px;
      outline: none;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    input:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18);
    }
    .toggle-vis {
      position: absolute;
      right: 10px;
      top: 50%;
      transform: translateY(-50%);
      background: transparent;
      border: none;
      color: var(--muted);
      cursor: pointer;
      font-size: 12px;
      padding: 4px 6px;
      border-radius: 6px;
    }
    .toggle-vis:hover { color: var(--text); }
    button.submit {
      width: 100%;
      padding: 12px 16px;
      border: none;
      border-radius: 10px;
      background: linear-gradient(135deg, #0ea5e9, #2563eb);
      color: #fff;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.15s, transform 0.08s;
    }
    button.submit:hover { opacity: 0.94; }
    button.submit:active { transform: translateY(1px); }
    button.submit:disabled { opacity: 0.6; cursor: wait; }
    .error {
      margin-top: 12px;
      font-size: 13px;
      color: var(--err);
      min-height: 18px;
    }
    .credit {
      margin-top: 18px;
      padding-top: 14px;
      border-top: 1px solid rgba(35, 51, 82, 0.75);
      font-size: 11.5px;
      color: var(--muted);
      line-height: 1.5;
    }
    .credit a { color: var(--accent); text-decoration: none; }
    .credit a:hover { text-decoration: underline; }
    .foot {
      margin-top: 12px;
      font-size: 11.5px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      gap: 8px;
      opacity: 0.85;
    }
  </style>
</head>
<body>
  <main class="card">
    <div class="brand">
      <div class="logo">FF</div>
      <div>
        <h1>FrontFinder AI — Global Portal</h1>
      </div>
    </div>
    <p class="sub">Global 14-Day 9-Boundary GFS Operational Forecast Viewer. Enter your access passcode to view maps, animated loops, and GeoJSON exports.</p>
    <form id="loginForm" autocomplete="off">
      <label for="pw">Access Passcode</label>
      <div class="input-wrap">
        <input id="pw" name="password" type="password" placeholder="Enter passcode" required autofocus />
        <button type="button" class="toggle-vis" id="toggleVis" aria-label="Toggle visibility">Show</button>
      </div>
      <button type="submit" class="submit" id="submitBtn">Sign In</button>
      <div class="error" id="errBox" role="alert"></div>
    </form>
    <div class="credit">
      Built upon <strong>FrontFinder AI</strong> by Justin, McGovern &amp; Allen (2025, <em>AMS AIES</em>,
      <a href="https://doi.org/10.1175/AIES-D-24-0043.1" target="_blank" rel="noopener">DOI: 10.1175/AIES-D-24-0043.1</a>;
      earlier work: Justin et al., 2023, <a href="https://doi.org/10.1175/AIES-D-22-0052.1" target="_blank" rel="noopener">10.1175/AIES-D-22-0052.1</a>;
      NSF AI2ES <a href="https://github.com/ai2es/fronts" target="_blank" rel="noopener">ai2es/fronts</a>),
      extended globally with 18-ch <code>model_8</code>, tropical <code>model_9_trop</code> (ITCZ, MT, TT), and 14-day 11-domain GFS 0.25&deg; guidance.
    </div>
    <div class="foot">
      <span>Edge-Protected HTTPS</span>
      <span>GFS 0.25&deg; &middot; 9 Boundaries</span>
    </div>
  </main>
  <script>
    const pw = document.getElementById("pw");
    const toggleVis = document.getElementById("toggleVis");
    const form = document.getElementById("loginForm");
    const errBox = document.getElementById("errBox");
    const submitBtn = document.getElementById("submitBtn");

    toggleVis.addEventListener("click", () => {
      const showing = pw.type === "text";
      pw.type = showing ? "password" : "text";
      toggleVis.textContent = showing ? "Show" : "Hide";
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.textContent = "";
      submitBtn.disabled = true;
      submitBtn.textContent = "Verifying...";
      try {
        const res = await fetch("/api/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ password: pw.value }),
          credentials: "same-origin"
        });
        if (res.ok) {
          window.location.reload();
          return;
        }
        const data = await res.json().catch(() => ({}));
        errBox.textContent = data.error || "Invalid passcode. Please try again.";
        pw.select();
      } catch (err) {
        errBox.textContent = "Network error while signing in. Please retry.";
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Sign In";
      }
    });
  </script>
</body>
</html>`;

export const PORTAL_HTML = `<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FrontFinder AI — Global 14-Day Forecast Portal</title>
  <style>
    :root {
      --bg: #0a111f;
      --panel: #111c30;
      --panel-2: #172540;
      --border: #243656;
      --text: #e6eefc;
      --muted: #93a7cb;
      --accent: #38bdf8;
      --accent-2: #2563eb;
      --stage-bg: #070d18;
      --shadow: 0 12px 34px rgba(0, 0, 0, 0.38);
    }
    [data-theme="light"] {
      --bg: #f1f5f9;
      --panel: #ffffff;
      --panel-2: #f8fafc;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --accent: #0284c7;
      --accent-2: #1d4ed8;
      --stage-bg: #e2e8f0;
      --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 6px 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      position: sticky;
      top: 0;
      z-index: 30;
    }
    .brand { display: flex; align-items: center; gap: 8px; }
    .logo {
      width: 28px;
      height: 28px;
      border-radius: 7px;
      background: linear-gradient(135deg, #0284c7, #6366f1);
      color: #fff;
      font-weight: 800;
      font-size: 13px;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .title-wrap h1 { margin: 0; font-size: 14.5px; font-weight: 700; letter-spacing: -0.02em; white-space: nowrap; }
    .top-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
    select, button {
      font-family: inherit;
      font-size: 12.5px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      padding: 5px 9px;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    select:hover, button:hover { border-color: var(--accent); }
    button.primary {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      color: #fff;
      border-color: transparent;
      font-weight: 600;
    }
    button.primary:hover { opacity: 0.92; }
    button.active {
      background: var(--accent-2);
      color: #fff;
      border-color: var(--accent);
      font-weight: 600;
    }
    .shell {
      max-width: 1920px;
      width: 100%;
      margin: 0 auto;
      padding: 6px 10px 16px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex: 1;
    }
    .domain-strip {
      display: flex;
      flex-wrap: nowrap;
      align-items: center;
      gap: 4px;
      overflow-x: auto;
      scrollbar-width: thin;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 4px 6px;
      -webkit-overflow-scrolling: touch;
    }
    .domain-strip::-webkit-scrollbar { height: 4px; }
    .domain-strip::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
    .domain-sep {
      width: 1px;
      height: 18px;
      background: var(--border);
      margin: 0 2px;
      flex-shrink: 0;
    }
    .domain-tab {
      padding: 4px 9px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .domain-tab .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); opacity: 0.45; }
    .domain-tab.cached .dot { background: #22c55e; opacity: 1; }
    .view-toggle {
      display: inline-flex;
      gap: 2px;
      background: var(--bg);
      padding: 2px;
      border-radius: 7px;
      border: 1px solid var(--border);
    }
    .view-toggle button { border: none; background: transparent; padding: 4px 9px; font-size: 12px; font-weight: 600; color: var(--muted); }
    .view-toggle button.active { background: var(--accent-2); color: #fff; }
    .stage-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 11px;
      overflow: hidden;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
    }
    .stage-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 5px 12px;
      border-bottom: 1px solid var(--border);
      background: var(--panel-2);
    }
    .stage-wrap {
      position: relative;
      background: var(--stage-bg);
      min-height: 360px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .stage-img {
      max-width: 100%;
      max-height: calc(100vh - 205px);
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
      cursor: zoom-in;
      user-select: none;
    }
    .hud-stamp {
      font-size: 12.5px;
      font-weight: 600;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .hud-stamp .lead { color: var(--accent); font-weight: 700; }
    .hud-zoom { font-size: 12px; padding: 5px 10px; font-weight: 600; }
    .loader-overlay {
      position: absolute;
      inset: 0;
      background: rgba(7, 13, 24, 0.72);
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 10px;
      color: #e6eefc;
      font-size: 13.5px;
      font-weight: 600;
      backdrop-filter: blur(4px);
      z-index: 5;
    }
    .loader-overlay.show { display: flex; }
    .spinner {
      width: 30px;
      height: 30px;
      border-radius: 50%;
      border: 3px solid rgba(56, 189, 248, 0.25);
      border-top-color: #38bdf8;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    .controls-deck {
      padding: 12px 16px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 10px;
      background: var(--panel);
    }
    .scrubber-row { display: flex; align-items: center; gap: 12px; }
    input[type="range"] { flex: 1; accent-color: var(--accent); height: 6px; cursor: pointer; }
    .transport-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
    .btn-group { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
    .quick-jumps { display: flex; flex-wrap: wrap; gap: 4px; }
    .quick-jumps button { padding: 5px 9px; font-size: 12px; font-weight: 600; }
    .telemetry-bar {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--panel-2);
      border: 1px solid var(--border);
    }
    .swatch { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
    .meta-note { font-size: 12px; color: var(--muted); }
    .attribution-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 16px;
      font-size: 12.2px;
      line-height: 1.55;
      color: var(--muted);
    }
    .attribution-card strong { color: var(--text); }
    .attribution-card a { color: var(--accent); text-decoration: none; }
    .attribution-card a:hover { text-decoration: underline; }
    .attr-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
    }
    .attr-head h2 {
      margin: 0;
      font-size: 13px;
      font-weight: 700;
      color: var(--text);
    }
    .attr-links { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; font-weight: 600; }
    .attr-updates {
      margin: 6px 0 0;
      padding-left: 18px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 4px 20px;
    }
    .lightbox {
      position: fixed;
      inset: 0;
      background: rgba(4, 8, 16, 0.94);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 100;
      padding: 16px;
      cursor: zoom-out;
    }
    .lightbox.open { display: flex; }
    .lightbox img { max-width: 97vw; max-height: 94vh; border-radius: 8px; box-shadow: 0 20px 60px rgba(0, 0, 0, 0.7); }
    .lightbox .close-hint {
      position: fixed;
      top: 14px;
      right: 18px;
      color: #cbd5e1;
      font-size: 13px;
      background: rgba(15, 23, 42, 0.8);
      padding: 6px 12px;
      border-radius: 8px;
      border: 1px solid #334155;
    }
    @media (max-width: 720px) {
      header { padding: 6px 10px; gap: 6px; }
      .title-wrap h1 { font-size: 13.5px; }
      .shell { padding: 4px 6px 14px; gap: 6px; }
      .stage-wrap { min-height: 240px; }
      .stage-img { max-height: 70vh; }
      .hud-stamp { font-size: 11px; gap: 6px; }
      .controls-deck { padding: 8px 10px; gap: 7px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">FF</div>
      <div class="title-wrap">
        <h1>FrontFinder Global</h1>
      </div>
    </div>
    <div class="top-controls">
      <select id="cycleSelect" aria-label="GFS Cycle"></select>
      <select id="domainSelect" aria-label="Map Domain"></select>
      <div class="view-toggle" role="tablist">
        <button id="modeScrubBtn" class="active" type="button">Scrubber</button>
        <button id="modeGifBtn" type="button">GIF</button>
      </div>
      <button id="themeBtn" type="button" title="Toggle Light/Dark theme">Light</button>
      <button id="logoutBtn" type="button">Sign Out</button>
    </div>
  </header>

  <main class="shell">
    <nav class="domain-strip" id="domainTabs" aria-label="Map Domains"></nav>

    <section class="stage-card">
      <div class="stage-header">
        <div class="hud-stamp" id="hudStamp">Loading latest forecast cycle...</div>
        <button class="hud-zoom" id="zoomBtn" type="button">Full Screen Zoom</button>
      </div>
      <div class="stage-wrap" id="stageWrap">
        <img id="stageImg" class="stage-img" alt="FrontFinder Forecast Map" />
        <div class="loader-overlay show" id="loader">
          <div class="spinner"></div>
          <div id="loaderText">Loading domain forecast frames...</div>
        </div>
      </div>

      <div class="controls-deck" id="scrubberDeck">
        <div class="scrubber-row">
          <span id="fhrMinLbl" style="font-size:12px;color:var(--muted);font-weight:600;">F000</span>
          <input id="fhrSlider" type="range" min="0" max="42" value="0" step="1" aria-label="Forecast Hour" />
          <span id="fhrMaxLbl" style="font-size:12px;color:var(--muted);font-weight:600;">F336</span>
        </div>

        <div class="transport-row">
          <div class="btn-group">
            <button id="firstBtn" type="button" title="First step (Home)">&laquo;</button>
            <button id="prevBtn" type="button" title="Previous step (&larr;)">&lsaquo; Prev</button>
            <button id="playBtn" type="button" class="primary" title="Play / Pause (Space)">&#9654; Play</button>
            <button id="nextBtn" type="button" title="Next step (&rarr;)">Next &rsaquo;</button>
            <button id="lastBtn" type="button" title="Last step (End)">&raquo;</button>
            <select id="fpsSelect" aria-label="Animation Speed" title="Animation speed">
              <option value="1">1 fps</option>
              <option value="2" selected>2 fps</option>
              <option value="3">3 fps</option>
              <option value="5">5 fps</option>
              <option value="8">8 fps</option>
            </select>
          </div>

          <div class="quick-jumps" id="quickJumps"></div>

          <div class="btn-group">
            <button id="dlPngBtn" type="button">Download PNG</button>
            <button id="dlGifBtn" type="button">Download GIF</button>
            <button id="dlGeoBtn" type="button">Download GeoJSON</button>
          </div>
        </div>
      </div>
    </section>

    <section class="telemetry-bar">
      <div class="badges" id="boundaryBadges"></div>
      <div class="meta-note" id="metaNote">Keys: &larr;/&rarr; step &middot; Space play/pause &middot; 1-9, 0, - domain &middot; Click map to zoom</div>
    </section>

    <footer class="attribution-card" id="researchCredit">
      <div class="attr-head">
        <h2>Research Attribution &amp; Operational Extensions</h2>
        <div class="attr-links">
          <a href="https://doi.org/10.1175/AIES-D-24-0043.1" target="_blank" rel="noopener">Justin et al. (2025) DOI</a>
          <a href="https://doi.org/10.1175/AIES-D-22-0052.1" target="_blank" rel="noopener">Justin et al. (2023) DOI</a>
          <a href="https://github.com/ai2es/fronts" target="_blank" rel="noopener">NSF AI2ES Repo</a>
          <a href="https://github.com/dave8506/fronts" target="_blank" rel="noopener">FrontFinder Global Repo &amp; Docs</a>
        </div>
      </div>
      <div>
        <strong>Foundational Research:</strong> Built upon <em>FrontFinder AI</em> by <strong>Andrew D. Justin, Amy McGovern, and John T. Allen (2025)</strong>,
        &ldquo;FrontFinder AI: Efficient Identification of Frontal Boundaries over the Continental United States and NOAA&rsquo;s Unified Surface Analysis Domain Using the UNET3+ Model Architecture,&rdquo;
        <em>Artificial Intelligence for the Earth Systems</em>, 4(1), e240043 (<a href="https://doi.org/10.1175/AIES-D-24-0043.1" target="_blank" rel="noopener">10.1175/AIES-D-24-0043.1</a>),
        and earlier work by <strong>Justin, Willingham, McGovern, and Allen (2023)</strong> (<a href="https://doi.org/10.1175/AIES-D-22-0052.1" target="_blank" rel="noopener">10.1175/AIES-D-22-0052.1</a>),
        originally developed with NSF AI2ES (<a href="https://github.com/ai2es/fronts" target="_blank" rel="noopener">ai2es/fronts</a>; CC0 1.0) using ERA5 reanalysis and NOAA/WPC human surface analyses.
      </div>
      <ul class="attr-updates">
        <li><strong>Global 0.25&deg; GFS Guidance:</strong> Circular-longitude &amp; Coriolis-equivariant hemispheric mirroring across 11 domains (Global, 8 continental/regional, 2 polar stereographic).</li>
        <li><strong>Desktop Operational Architecture:</strong> 18-ch 3D <code>model_8</code> (CF, WF, SF, OF, TROF, DL, TT) + 2D <code>model_9_trop</code> (ITCZ, MT, TT) trained on GFS 0.25&deg; fields.</li>
        <li><strong>Probability Shading Semantics:</strong> F000-calibrated shading reflects local boundary-detection confidence in the deterministic GFS solution, not ensemble positional uncertainty.</li>
        <li><strong>14-Day Automation:</strong> 6-hourly GFS runs (F000&ndash;F168 6h + F180&ndash;F336 12h), GeoJSON/GIF loops, and edge-protected Cloudflare Workers portal.</li>
      </ul>
    </footer>
  </main>

  <div class="lightbox" id="lightbox">
    <span class="close-hint">Click anywhere or press Esc to close</span>
    <img id="lightboxImg" alt="Zoomed Forecast Map" />
  </div>

  <script>
    const DOMAIN_LABELS = {
      global: "Global",
      conus: "CONUS",
      americas: "C/S America",
      europe: "Europe (0\u00b0)",
      mideast: "Middle East",
      tropical: "Tropical Belt",
      sh_aus: "Australia / SH",
      rus_nw_asia: "RUS/N.W. Asia",
      china_se_asia: "China/S.E. Asia",
      north_pole: "N. Pole",
      south_pole: "S. Pole"
    };
    const DOMAIN_ORDER = [
      "global", "conus", "americas", "europe", "mideast", "tropical", "sh_aus",
      "rus_nw_asia", "china_se_asia", "north_pole", "south_pole"
    ];
    const BOUNDARY_META = [
      ["CF", "Cold Front", "#1d4ed8"],
      ["WF", "Warm Front", "#dc2626"],
      ["SF", "Stationary", "#16a34a"],
      ["OF", "Occluded", "#9333ea"],
      ["TROF", "Trough", "#92400e"],
      ["DL", "Dryline", "#d97706"],
      ["TT", "Trop Wave", "#f97316"],
      ["ITCZ", "ITCZ/NETWC", "#0284c7"],
      ["MT", "Monsoon Trough", "#e11d48"]
    ];

    const state = {
      cycles: [],
      cycleTag: null,
      manifest: null,
      domain: "global",
      viewMode: "scrub",
      fhrs: [],
      stepIndex: 0,
      playing: false,
      timer: null,
      packCache: new Map(),
      geojsonPackCache: new Map(),
      gifUrlCache: new Map()
    };

    const el = Object.fromEntries([
      "cycleSelect","domainSelect","domainTabs","modeScrubBtn","modeGifBtn","stageImg","hudStamp",
      "loader","loaderText","fhrSlider","fhrMinLbl","fhrMaxLbl","firstBtn","prevBtn",
      "playBtn","nextBtn","lastBtn","fpsSelect","quickJumps","dlPngBtn","dlGifBtn",
      "dlGeoBtn","boundaryBadges","themeBtn","logoutBtn","zoomBtn","lightbox","lightboxImg"
    ].map(id => [id, document.getElementById(id)]));

    function showLoader(msg) { el.loaderText.textContent = msg; el.loader.classList.add("show"); }
    function hideLoader() { el.loader.classList.remove("show"); }
    function formatLead(fhr) {
      const d = Math.floor(fhr / 24), h = fhr % 24;
      return d > 0 ? ("+" + d + "d " + String(h).padStart(2, "0") + "h") : ("+" + String(h).padStart(2, "0") + "h");
    }
    function formatUtc(iso) { return iso ? iso.replace("T", " ").replace(":00Z", "Z") : ""; }
    function parseFFPK(ab) {
      const dv = new DataView(ab);
      const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
      if (magic !== "FFPK") throw new Error("Invalid FFPK bundle header");
      const hlen = dv.getUint32(4, true);
      const header = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 8, hlen)));
      return { header, bytes: new Uint8Array(ab), payloadOffset: 8 + hlen };
    }
    function getActiveDomains() {
      const mDoms = state.manifest?.domains;
      if (Array.isArray(mDoms) && mDoms.length) {
        return DOMAIN_ORDER.filter(d => mDoms.includes(d));
      }
      return DOMAIN_ORDER;
    }
    const DOMAIN_GROUPS = [
      { label: "Global", domains: ["global"] },
      { label: "Continental & Regional", domains: ["conus", "americas", "europe", "mideast", "tropical", "sh_aus", "rus_nw_asia", "china_se_asia"] },
      { label: "Polar", domains: ["north_pole", "south_pole"] }
    ];
    function buildDomainTabs() {
      const active = getActiveDomains();
      el.domainTabs.innerHTML = "";
      el.domainSelect.innerHTML = "";
      const keyHints = ["1","2","3","4","5","6","7","8","9","0","-"];
      let firstGroup = true;
      DOMAIN_GROUPS.forEach(grp => {
        const grpDoms = grp.domains.filter(d => active.includes(d));
        if (!grpDoms.length) return;
        if (!firstGroup) {
          const sep = document.createElement("span");
          sep.className = "domain-sep";
          el.domainTabs.appendChild(sep);
        }
        firstGroup = false;
        const og = document.createElement("optgroup");
        og.label = grp.label;
        grpDoms.forEach(d => {
          const idx = active.indexOf(d);
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "domain-tab" + (d === state.domain ? " active" : "") + (state.packCache.has(state.cycleTag + "/" + d) ? " cached" : "");
          btn.innerHTML = '<span class="dot"></span>' + (DOMAIN_LABELS[d] || d);
          btn.title = (DOMAIN_LABELS[d] || d) + (keyHints[idx] ? " (Key " + keyHints[idx] + ")" : "");
          btn.addEventListener("click", () => selectDomain(d));
          el.domainTabs.appendChild(btn);

          const opt = document.createElement("option");
          opt.value = d;
          opt.textContent = DOMAIN_LABELS[d] || d;
          if (d === state.domain) opt.selected = true;
          og.appendChild(opt);
        });
        el.domainSelect.appendChild(og);
      });
    }
    function buildQuickJumps() {
      el.quickJumps.innerHTML = "";
      [["D0", 0], ["D2", 48], ["D5", 120], ["D7", 168], ["D10", 240], ["D14", 336]].forEach(([label, targetFhr]) => {
        const idx = state.fhrs.indexOf(targetFhr);
        if (idx === -1) return;
        const b = document.createElement("button");
        b.type = "button"; b.textContent = label;
        b.title = "Jump to F" + String(targetFhr).padStart(3, "0");
        b.addEventListener("click", () => { stopPlay(); setStep(idx); });
        el.quickJumps.appendChild(b);
      });
    }
    async function ensureDomainPack(cycleTag, domain) {
      const ck = cycleTag + "/" + domain;
      if (state.packCache.has(ck)) return state.packCache.get(ck);
      showLoader("Loading " + (DOMAIN_LABELS[domain] || domain) + " (" + state.fhrs.length + " frames)...");
      const res = await fetch("/api/cycle/" + encodeURIComponent(cycleTag) + "/pack/" + encodeURIComponent(domain), { credentials: "same-origin" });
      if (res.status === 401) { window.location.reload(); return null; }
      if (!res.ok) throw new Error("Pack load failed (" + res.status + ")");
      const { header, bytes, payloadOffset } = parseFFPK(await res.arrayBuffer());
      const mime = header.mime || "image/webp";
      const fm = new Map();
      for (const [fhrStr, [off, len]] of Object.entries(header.entries)) {
        fm.set(Number(fhrStr), URL.createObjectURL(new Blob([bytes.subarray(payloadOffset + off, payloadOffset + off + len)], { type: mime })));
      }
      state.packCache.set(ck, fm);
      buildDomainTabs();
      return fm;
    }
    async function ensureGif(cycleTag, domain) {
      const ck = cycleTag + "/" + domain;
      if (state.gifUrlCache.has(ck)) return state.gifUrlCache.get(ck);
      showLoader("Streaming " + (DOMAIN_LABELS[domain] || domain) + " animated GIF loop...");
      const res = await fetch("/api/cycle/" + encodeURIComponent(cycleTag) + "/gif/" + encodeURIComponent(domain), { credentials: "same-origin" });
      if (res.status === 401) { window.location.reload(); return null; }
      if (!res.ok) throw new Error("GIF load failed (" + res.status + ")");
      const url = URL.createObjectURL(await res.blob());
      state.gifUrlCache.set(ck, url);
      return url;
    }
    async function renderCurrentView() {
      if (!state.cycleTag || !state.manifest) return;
      try {
        if (state.viewMode === "gif") {
          const u = await ensureGif(state.cycleTag, state.domain);
          if (u) { el.stageImg.src = u; el.lightboxImg.src = u; }
          el.hudStamp.innerHTML = '<span>GFS Init <strong>' + formatUtc(state.manifest.cycle_utc) + '</strong></span><span class="lead">' + (DOMAIN_LABELS[state.domain] || state.domain) + ' &mdash; Full 14-Day Animated Loop (' + state.fhrs.length + ' frames)</span>';
          hideLoader(); return;
        }
        const fm = await ensureDomainPack(state.cycleTag, state.domain);
        if (!fm) return;
        const fhr = state.fhrs[state.stepIndex];
        const u = fm.get(fhr);
        if (u) { el.stageImg.src = u; if (el.lightbox.classList.contains("open")) el.lightboxImg.src = u; }
        el.fhrSlider.value = String(state.stepIndex);
        const step = (state.manifest.steps || []).find(s => s.fhr === fhr);
        el.hudStamp.innerHTML = '<span>Init <strong>' + formatUtc(state.manifest.cycle_utc) + '</strong></span><span class="lead">F' + String(fhr).padStart(3, "0") + ' (' + formatLead(fhr) + ')</span><span>Valid <strong>' + (step ? formatUtc(step.valid_time_utc) : '') + '</strong></span>';
        const counts = step?.boundary_counts || {};
        el.boundaryBadges.innerHTML = BOUNDARY_META.map(([c, l, col]) => '<span class="badge" title="' + l + '"><span class="swatch" style="background:' + col + '"></span>' + c + ": " + (counts[c] ?? 0) + "</span>").join("");
        hideLoader();
      } catch (err) { el.loaderText.textContent = "Error: " + err.message; }
    }
    function setStep(idx) {
      if (!state.fhrs.length) return;
      state.stepIndex = ((idx % state.fhrs.length) + state.fhrs.length) % state.fhrs.length;
      renderCurrentView();
    }
    function startPlay() {
      if (state.viewMode !== "scrub") setViewMode("scrub");
      if (state.playing) return;
      state.playing = true; el.playBtn.innerHTML = "&#10074;&#10074; Pause";
      const tick = () => { if (!state.playing) return; setStep(state.stepIndex + 1); state.timer = setTimeout(tick, Math.round(1000 / (Number(el.fpsSelect.value) || 2))); };
      state.timer = setTimeout(tick, Math.round(1000 / (Number(el.fpsSelect.value) || 2)));
    }
    function stopPlay() { state.playing = false; if (state.timer) { clearTimeout(state.timer); state.timer = null; } el.playBtn.innerHTML = "&#9654; Play"; }
    function setViewMode(m) { state.viewMode = m; el.modeScrubBtn.classList.toggle("active", m === "scrub"); el.modeGifBtn.classList.toggle("active", m === "gif"); if (m === "gif") stopPlay(); renderCurrentView(); }
    async function selectDomain(d) { state.domain = d; buildDomainTabs(); await renderCurrentView(); }
    async function loadCycle(tag) {
      stopPlay(); state.cycleTag = tag;
      showLoader("Loading cycle manifest (" + tag + ")...");
      const res = await fetch("/api/cycle/" + encodeURIComponent(tag) + "/manifest", { credentials: "same-origin" });
      if (res.status === 401) { window.location.reload(); return; }
      state.manifest = await res.json();
      const activeDoms = getActiveDomains();
      if (!activeDoms.includes(state.domain)) state.domain = activeDoms[0] || "global";
      state.fhrs = state.manifest.forecast_hours_completed || [];
      state.stepIndex = 0;
      el.fhrSlider.min = "0"; el.fhrSlider.max = String(Math.max(0, state.fhrs.length - 1)); el.fhrSlider.value = "0";
      el.fhrMinLbl.textContent = "F" + String(state.fhrs[0] ?? 0).padStart(3, "0");
      el.fhrMaxLbl.textContent = "F" + String(state.fhrs[state.fhrs.length - 1] ?? 336).padStart(3, "0");
      buildQuickJumps(); buildDomainTabs(); await renderCurrentView();
    }
    async function downloadCurrentPng() {
      if (!state.cycleTag || !state.fhrs.length) return;
      const fhr = state.fhrs[state.stepIndex];
      const fm = await ensureDomainPack(state.cycleTag, state.domain);
      const u = fm?.get(fhr); if (!u) return;
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
        c.getContext("2d").drawImage(img, 0, 0);
        c.toBlob(b => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "frontfinder_" + state.cycleTag + "_" + state.domain + "_F" + String(fhr).padStart(3, "0") + ".png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }, "image/png");
      };
      img.src = u;
    }
    function downloadCurrentGif() {
      if (!state.cycleTag) return;
      const a = document.createElement("a"); a.href = "/api/cycle/" + encodeURIComponent(state.cycleTag) + "/gif/" + encodeURIComponent(state.domain) + "?download=1";
      a.download = "frontfinder_" + state.cycleTag + "_" + state.domain + "_loop.gif"; a.click();
    }
    async function downloadCurrentGeoJson() {
      if (!state.cycleTag || !state.fhrs.length) return;
      const fhr = state.fhrs[state.stepIndex];
      el.dlGeoBtn.disabled = true; el.dlGeoBtn.textContent = "Preparing...";
      try {
        let pack = state.geojsonPackCache.get(state.cycleTag);
        if (!pack) {
          const res = await fetch("/api/cycle/" + encodeURIComponent(state.cycleTag) + "/geojson-pack", { credentials: "same-origin" });
          if (res.status === 401) { window.location.reload(); return; }
          if (!res.ok) throw new Error("GeoJSON archive unavailable");
          pack = parseFFPK(await res.arrayBuffer());
          state.geojsonPackCache.set(state.cycleTag, pack);
        }
        const entry = pack.header.entries[String(fhr)];
        if (!entry) throw new Error("No GeoJSON for this step");
        const gz = pack.bytes.subarray(pack.payloadOffset + entry[0], pack.payloadOffset + entry[0] + entry[1]);
        const ds = new DecompressionStream("gzip");
        const outBuf = await new Response(new Blob([gz]).stream().pipeThrough(ds)).arrayBuffer();
        const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([outBuf], { type: "application/geo+json" }));
        a.download = "fronts_global_v3_" + state.cycleTag + "_F" + String(fhr).padStart(3, "0") + ".geojson"; a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      } catch (err) { alert("GeoJSON download failed: " + err.message); }
      finally { el.dlGeoBtn.disabled = false; el.dlGeoBtn.textContent = "Download GeoJSON"; }
    }
    async function init() {
      const qDom = new URLSearchParams(window.location.search).get("domain");
      if (qDom && DOMAIN_ORDER.includes(qDom)) state.domain = qDom;
      try {
        const res = await fetch("/api/index", { credentials: "same-origin" });
        if (res.status === 401) { window.location.reload(); return; }
        if (!res.ok) { hideLoader(); el.hudStamp.textContent = "No forecast cycles published yet."; return; }
        const idx = await res.json();
        state.cycles = idx.cycles || [];
        if (!state.cycles.length) { hideLoader(); el.hudStamp.textContent = "Waiting for first published forecast cycle..."; return; }
        el.cycleSelect.innerHTML = state.cycles.map((c, i) => '<option value="' + c.cycle_tag + '">GFS ' + formatUtc(c.cycle_utc) + ' (' + c.num_steps + ' steps)' + (i === 0 ? ' — Latest' : '') + '</option>').join("");
        await loadCycle(state.cycles[0].cycle_tag);
      } catch (err) { el.loaderText.textContent = "Error: " + err.message; }
    }
    el.cycleSelect.addEventListener("change", e => loadCycle(e.target.value));
    el.domainSelect.addEventListener("change", e => selectDomain(e.target.value));
    el.modeScrubBtn.addEventListener("click", () => setViewMode("scrub"));
    el.modeGifBtn.addEventListener("click", () => setViewMode("gif"));
    el.fhrSlider.addEventListener("input", e => { stopPlay(); setStep(Number(e.target.value)); });
    el.firstBtn.addEventListener("click", () => { stopPlay(); setStep(0); });
    el.prevBtn.addEventListener("click", () => { stopPlay(); setStep(state.stepIndex - 1); });
    el.nextBtn.addEventListener("click", () => { stopPlay(); setStep(state.stepIndex + 1); });
    el.lastBtn.addEventListener("click", () => { stopPlay(); setStep(state.fhrs.length - 1); });
    el.playBtn.addEventListener("click", () => state.playing ? stopPlay() : startPlay());
    el.dlPngBtn.addEventListener("click", downloadCurrentPng);
    el.dlGifBtn.addEventListener("click", downloadCurrentGif);
    el.dlGeoBtn.addEventListener("click", downloadCurrentGeoJson);
    el.themeBtn.addEventListener("click", () => { const n = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"; document.documentElement.setAttribute("data-theme", n); el.themeBtn.textContent = n === "dark" ? "Light" : "Dark"; });
    el.logoutBtn.addEventListener("click", async () => { await fetch("/api/logout", { method: "POST", credentials: "same-origin" }); window.location.reload(); });
    const openLb = () => { if (!el.stageImg.src) return; el.lightboxImg.src = el.stageImg.src; el.lightbox.classList.add("open"); };
    el.stageImg.addEventListener("click", openLb); el.zoomBtn.addEventListener("click", openLb);
    el.lightbox.addEventListener("click", () => el.lightbox.classList.remove("open"));
    window.addEventListener("keydown", e => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "Escape") { el.lightbox.classList.remove("open"); return; }
      if (e.key === "ArrowRight") { e.preventDefault(); stopPlay(); setStep(state.stepIndex + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); stopPlay(); setStep(state.stepIndex - 1); }
      else if (e.key === "Home") { e.preventDefault(); stopPlay(); setStep(0); }
      else if (e.key === "End") { e.preventDefault(); stopPlay(); setStep(state.fhrs.length - 1); }
      else if (e.key === " ") { e.preventDefault(); state.playing ? stopPlay() : startPlay(); }
      else if (e.key >= "1" && e.key <= "9") { const d = getActiveDomains()[Number(e.key) - 1]; if (d) selectDomain(d); }
      else if (e.key === "0") { const d = getActiveDomains()[9]; if (d) selectDomain(d); }
      else if (e.key === "-") { const d = getActiveDomains()[10]; if (d) selectDomain(d); }
    });
    init();
  </script>
</body>
</html>`;
