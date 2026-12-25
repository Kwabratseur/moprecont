"use strict";
// heatmind-lab --smoke=picture.png: does the installed app really work here? It waits until the simulated house
// lives and Diorama and the control page draw it, changes one control, saves a picture, moves to another house,
// watches a Home Assistant that still has the first one, and stops. CI runs this.
const fs = require("node:fs");
const http = require("node:http");

module.exports = async (win, picture, quit) => {
  picture = picture || "smoke.png";
  const log = picture.replace(/(\.png)?$/, ".log"); fs.writeFileSync(log, "");
  const say = text => { console.log("[smoke] " + text); fs.appendFileSync(log, "[smoke] " + text + "\n"); };       // a Windows app has no console
  try { await run(win, picture, say); } catch (error) {
    say("FAILED " + error.message); process.exitCode = 1;
    try {                                                       // what was on the screen, to find out why
      fs.writeFileSync(picture.replace(/(\.png)?$/, "-failed.png"), (await win.webContents.capturePage()).toPNG());
      say("on the screen: " + await win.webContents.executeJavaScript(`[document, ...Object.values(LAB.frames).filter(f => !f.hidden).map(f => f.contentDocument)].map(d => d.body.innerText).join(" | ").replace(/\\s+/g, " ").slice(0, 1500)`));
    } catch (again) { say("no picture of it: " + again.message); }
  }
  await quit();
};

async function run(win, picture, say) {
  const ask = code => win.webContents.executeJavaScript(`(() => { try { return ${code}; } catch (e) { return false; } })()`);
  const until = async (what, code, seconds) => {
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await new Promise(r => setTimeout(r, 500))) if (await ask(code)) { say(what); return; }
    throw new Error(`not in time: ${what}; ${JSON.stringify(await ask("LAB.status"))?.slice(0, 500)}`);
  };
  await until("the simulated house runs", `LAB.status.state === "running"`, 120);
  await until("Diorama draws it", "!!LAB.frames.diorama.contentWindow.HM_DIO.app", 60);
  await new Promise(r => setTimeout(r, 6000));
  const image = await win.webContents.capturePage(), bits = image.toBitmap(), colours = new Set();
  fs.writeFileSync(picture, image.toPNG());
  for (let i = 0; i + 3 < bits.length; i += 4 * 97) colours.add(bits.readUInt32LE(i));
  say(`picture ${image.getSize().width} x ${image.getSize().height}, ${colours.size} colours`);
  if (colours.size < 300) throw new Error("the picture is (almost) empty");
  await ask(`document.querySelector("home-assistant").hass.callService("select", "select_option", { entity_id: "select.mpc_heating_profiel", option: "Zuinig" }) && true`);
  await until("the house takes a new choice", `!LAB.status.error && document.querySelector("home-assistant").hass.states["select.mpc_heating_profiel"].state === "Zuinig"`, 30);
  await ask(`LAB.open("mpc") || true`);
  await until("the control page draws it", `LAB.frames.mpc.contentWindow.document.querySelectorAll("svg").length > 2`, 60);

  // the guide: every step points at something that is there
  const tour = "HM_TOUR.open(document)";
  await ask("LAB.guide() && true");
  await until("the guide opens with its examples", `[...${tour}.card.querySelectorAll(".lijst")].some(l => l.children.length > 5)`, 20);
  await ask(`${tour}.card.querySelector(".lijst button").click() || true`);
  const steps = await ask(`${tour}.count`);
  if (!(steps > 8)) throw new Error("the tour of the app has " + steps + " steps");
  for (let i = 0; i < steps; i++) {
    await until(`step ${i + 1} of the tour`, `${tour}.k === ${i} && !${tour}.ring.hidden`, 60);
    await ask(`${tour}.go(${i + 1}) || true`);
  }
  await until("the tour ends", `!${tour}`, 10);
  await ask(`LAB.open("house"), LAB.explain(), true`);
  await until("every field explains itself, in the app and in the page in it", `${tour}.explain && LAB.shown(document).length && LAB.shown(document).every(([d]) => HM_TOUR.open(d)) && window.HM_HELP.rows("lab-house").length > 20`, 30);
  await ask(`HM_TOUR.close(document) || true`);

  // another house, and a Home Assistant with the first one: what is simulated and what is real may never mix
  const whatIf = "LAB.frames.whatif.contentWindow.document", rooms = `LAB.frames.diorama.contentWindow.HM_DIO.app.g.rooms.map(r => r.name).sort().join()`;
  await ask(`LAB.open("diorama") || true`);
  const first = await ask(rooms), [mpc, live, states] = await ask(`Promise.all(["mpc", "live", "states"].map(n => fetch("/local/house/" + n + ".json").then(r => r.json())))`);
  const other = await ask(`fetch("/api/houses").then(r => r.json()).then(async o => { const h = o.standard.at(-1).house;
    await fetch("/api/houses/use", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ house: h }) }); return h.rooms.map(r => r.name).sort().join(); })`);
  if (!first || !other || first === other) throw new Error(`two different houses expected: ${first} / ${other}`);
  await until("Diorama follows to another house", `${rooms} === ${JSON.stringify(other)}`, 90);
  const ha = http.createServer((req, res) => {
    const body = { "/local/house/mpc.json": mpc, "/local/house/live.json": live, "/api/": { message: "API running." },
      "/api/states": Object.entries(states).map(([entity_id, s]) => ({ entity_id, ...s })) }[req.url];
    res.statusCode = body && req.method === "GET" ? 200 : 404; res.end(JSON.stringify(body || {}));
  });
  await new Promise(r => ha.listen(0, "127.0.0.1", r));
  try {
    await ask(`(() => { LAB.connect(); document.getElementById("ha-url").value = "http://127.0.0.1:${ha.address().port}"; document.getElementById("ha-token").value = "smoke"; document.getElementById("ha-ok").click(); return true; })()`);
    await until("a real house shows its own rooms", `LAB.source === "ha" && ${rooms} === ${JSON.stringify(first)}`, 60);
    await until("and says that it is live", `document.body.dataset.bron === "live"`, 20);
    await ask(`LAB.open("whatif") || true`);
    await until("the page What if offers to take that house", `${whatIf}.querySelector("#vraag button").getAttribute("aria-pressed") === "true" && !!${whatIf}.querySelector("#vraag .btn.primary")`, 30);
    await ask(`${whatIf}.querySelector("#vraag .btn.primary").click() || true`);
    await until("and copies it", `${whatIf}.querySelectorAll(".veld").length > 5`, 90);
  } finally { ha.close(); ha.closeAllConnections(); }
  await ask(`fetch("/api/whatif/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ way: "ahead", days: 0.25, name: "Smoke", variants: [{ label: "Larger battery", change: { house: { battery_kwh: 20 } } }] }) }).then(() => LAB.activity()).then(() => true)`);
  await until("a house with a larger battery is calculated", `!!document.querySelector(".bericht .primary")`, 480);   // a slow machine without a graphics card shares its cores with the drawing
  await ask(`document.querySelector(".bericht .primary").click() || true`);
  await until("and are next to each other", `${whatIf}.querySelectorAll("tbody td b").length === 2`, 60);
  const library = "LAB.frames.library.contentWindow.document";
  await ask(`LAB.open("library") || true`);
  await until("the library opens", `!!${library}.querySelector("#lijst") && document.body.dataset.bron === "saved"`, 30);
  await ask(`fetch("/api/restart?days=0.125&step_s=3600&workers=2", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }).then(() => LAB.activity()).then(() => true)`);
  await until("a finished test is reported", `!!document.querySelector(".bericht .primary")`, 60);
  await ask(`document.querySelector(".bericht .primary").click() || true`);
  await until("and shown with its curves", `${library}.querySelectorAll("figure svg path").length > 2`, 60);
  const settings = "LAB.frames.settings.contentWindow.document";
  await ask(`LAB.open("settings") || true`);
  await until("the settings know the connected house", `${settings}.querySelector("#s-ha input").value.startsWith("http://127.0.0.1:")`, 30);
  await ask(`${settings}.querySelector("#ai-aan").click() || true`);
  await until("an AI assistant is let in", `${settings}.querySelectorAll("#s-ai .chips button").length === 6 && ${settings}.querySelector("#s-ai pre").textContent.includes("/mcp")`, 30);
  await ask(`${settings}.querySelector("#ai-aan").click() || true`);
  await until("and out again", `!${settings}.querySelector("#s-ai pre")`, 30);
  say("ok");
}
