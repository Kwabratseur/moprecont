"use strict";
// The window around HeatMind Lab. All the work happens in the engine (bench/desktop_app.py, frozen into one
// folder): this file starts it, shows its pages and stops it again.
const { app, BrowserWindow, Menu, dialog, session, shell } = require("electron");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const WAIT_MS = 90000;                       // the first start after an install can be slow (virus scanner)
let engine = null, origin = null, win = null, quitting = false;
const said = [];                             // the last lines of the engine, for when it cannot start

const nl = () => app.getLocale().toLowerCase().startsWith("nl");
const T = (en, dutch) => nl() ? dutch : en;

function command() {
  if (process.env.HEATMIND_LAB_ENGINE) return [process.env.HEATMIND_LAB_ENGINE, []];
  const name = process.platform === "win32" ? "moprecont-app.exe" : "moprecont-app";
  const packed = path.join(process.resourcesPath, "engine", name);
  return app.isPackaged ? [packed, []] : [process.env.PYTHON || "python3", ["-m", "bench.desktop_app"]];
}

function startEngine() {
  const data = path.join(app.getPath("userData"), "lab"), [program, first] = command(), root = path.join(__dirname, "..");
  const env = { ...process.env };
  if (!app.isPackaged) env.PYTHONPATH = [path.join(root, "src"), root].join(path.delimiter);
  return new Promise((resolve, reject) => {
    engine = spawn(program, [...first, "--no-browser", "--with-parent", "--data", data],
      { cwd: app.isPackaged ? app.getPath("userData") : root, env, stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
    const fail = why => reject(new Error([...said, why].join("\n"))), timer = setTimeout(() => fail(T("no answer from the engine", "geen antwoord van de motor")), WAIT_MS);
    const listen = stream => {
      let rest = "";
      stream.setEncoding("utf8");
      stream.on("data", text => {
        const lines = (rest + text).split(/\r?\n/); rest = lines.pop();
        for (const line of lines) {
          said.push(line); said.splice(0, said.length - 30);
          if (line.startsWith("[app] ")) { clearTimeout(timer); resolve(JSON.parse(line.slice(6)).url); }
        }
      });
    };
    listen(engine.stdout); listen(engine.stderr);
    engine.stdin.on("error", () => {});
    engine.on("error", error => { clearTimeout(timer); fail(error.message); });
    engine.on("exit", code => {
      clearTimeout(timer); fail(T(`the engine stopped (${code})`, `de motor is gestopt (${code})`)); engine = null;
      if (origin && !quitting) {
        dialog.showErrorBox("HeatMind Lab", T("The engine stopped unexpectedly. Start HeatMind Lab again.\n\n", "De motor is onverwacht gestopt. Start HeatMind Lab opnieuw.\n\n") + said.slice(-8).join("\n"));
        quit();
      }
    });
  });
}

function stopEngine() {                      // closing its input asks the engine to clean up and stop
  const child = engine;
  if (!child) return Promise.resolve();
  return new Promise(resolve => {
    const timer = setTimeout(() => {
      if (process.platform === "win32") spawn("taskkill", ["/F", "/T", "/PID", String(child.pid)], { windowsHide: true }).on("exit", resolve);
      else { child.kill("SIGKILL"); resolve(); }
    }, 12000);
    child.once("exit", () => { clearTimeout(timer); resolve(); });
    child.stdin.end();
  });
}

async function quit() {                      // out of sight at once; the engine gets the time to clean up
  if (quitting) return;
  quitting = true;
  if (win && !win.isDestroyed()) {
    try { fs.writeFileSync(placeFile(), JSON.stringify({ ...win.getNormalBounds(), maximized: win.isMaximized() })); } catch { /* not worth a message */ }
    win.hide();
  }
  await stopEngine();
  app.exit(process.exitCode || 0);
}

const placeFile = () => path.join(app.getPath("userData"), "window.json");
function place() {
  try { const p = JSON.parse(fs.readFileSync(placeFile(), "utf8")); if (p.width >= 600 && p.height >= 400) return p; } catch { /* the first time */ }
  return { width: 1440, height: 920 };
}

function menu() {
  const mac = process.platform === "darwin";
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(mac ? [{ role: "appMenu" }, { role: "editMenu" }] : [{ label: T("File", "Bestand"), submenu: [{ role: "quit", label: T("Quit", "Afsluiten") }] }]),
    { label: T("View", "Beeld"), submenu: [{ role: "reload", label: T("Reload", "Vernieuwen") }, { type: "separator" }, { role: "resetZoom", label: T("Actual size", "Ware grootte") },
      { role: "zoomIn", label: T("Larger", "Groter") }, { role: "zoomOut", label: T("Smaller", "Kleiner") }, { role: "togglefullscreen", label: T("Full screen", "Volledig scherm") }, { type: "separator" },
      { role: "toggleDevTools", label: T("Developer tools", "Ontwikkelhulpmiddelen") }] },
    { label: "Help", submenu: [{ label: T("Open the data folder", "Gegevensmap openen"), click: () => shell.openPath(path.join(app.getPath("userData"), "lab")) },
      { label: T("Project on GitHub", "Project op GitHub"), click: () => shell.openExternal("https://github.com/Kwabratseur/moprecont") }] },
  ]));
}

async function open() {
  const at = place();
  win = new BrowserWindow({ ...at, minWidth: 420, minHeight: 480, title: "HeatMind Lab", backgroundColor: "#1c2630", autoHideMenuBar: true,
    icon: path.join(__dirname, "icon.png"), webPreferences: { contextIsolation: true, sandbox: true, nodeIntegration: false, spellcheck: false } });
  if (at.maximized) win.maximize();
  win.on("close", event => { event.preventDefault(); quit(); });
  // the window only ever shows the engine's own pages; a link to somewhere else opens in the browser
  const outside = url => { if (/^https:\/\//.test(url)) shell.openExternal(url); };
  win.webContents.setWindowOpenHandler(({ url }) => { outside(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (event, url) => { if (!origin || new URL(url).origin !== origin) { event.preventDefault(); outside(url); } });
  const loading = extra => win.loadFile(path.join(__dirname, "loading.html"), { query: { lang: nl() ? "nl" : "en", ...extra } });
  await loading();
  try {
    const url = await startEngine();
    origin = new URL(url).origin;
    if (!win.isDestroyed()) await win.loadURL(url);
    if (app.commandLine.hasSwitch("smoke")) await require("./smoke.js")(win, app.commandLine.getSwitchValue("smoke"), quit);
  } catch (error) {
    if (app.commandLine.hasSwitch("smoke")) { console.error(error.message); process.exitCode = 1; return quit(); }
    if (!quitting && !win.isDestroyed()) await loading({ error: error.message.slice(-3000) });
  }
}

app.commandLine.appendSwitch("disable-component-update");      // the app has everything it needs with it
if (app.commandLine.hasSwitch("smoke")) app.setPath("userData", fs.mkdtempSync(path.join(app.getPath("temp"), "heatmind-lab-")));      // never somebody's own houses and settings
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
  app.whenReady().then(() => {
    session.defaultSession.setSpellCheckerLanguages([]);         // it would fetch dictionaries from the internet
    session.defaultSession.setSpellCheckerEnabled(false);
    session.defaultSession.setPermissionRequestHandler((contents, permission, answer) => answer(["clipboard-sanitized-write", "fullscreen", "notifications"].includes(permission)));
    menu();
    return open();
  });
  app.on("before-quit", event => { event.preventDefault(); quit(); });
}
