"use strict";
// heatmind-lab --smoke=picture.png: does the installed app really work here? It waits until the simulated house
// lives and Diorama and the control page draw it, changes one control, saves a picture and stops. CI runs this.
const fs = require("node:fs");

module.exports = async (win, picture, quit) => {
  picture = picture || "smoke.png";
  const log = picture.replace(/(\.png)?$/, ".log"); fs.writeFileSync(log, "");
  const say = text => { console.log("[smoke] " + text); fs.appendFileSync(log, "[smoke] " + text + "\n"); };       // a Windows app has no console
  try { await run(win, picture, say); } catch (error) { say("FAILED " + error.message); process.exitCode = 1; }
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
  say("ok");
}
