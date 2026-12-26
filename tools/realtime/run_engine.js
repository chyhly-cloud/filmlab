// 在 headless Chromium 里跑 realtime/engine.js (WebGL2)。用法: node run_engine.js jobs.json   (由 compare.py 调用)
// jobs: {data: 烘焙目录, jobs: [{photo, u: [随机数], size, film, par, out}]}
const { chromium } = require("playwright"), fs = require("fs"), path = require("path");
(async () => {
  const J = JSON.parse(fs.readFileSync(process.argv[2])), b = await chromium.launch(), p = await b.newPage();
  p.on("console", m => { if (m.type() === "error") console.error("page:", m.text()); }); p.on("pageerror", e => console.error("pageerror:", e.message));
  await p.setContent("<canvas id=c></canvas>"); await p.addScriptTag({ path: path.join(__dirname, "../../realtime/engine.js") });
  const rd = f => JSON.parse(fs.readFileSync(path.join(J.data, f)));
  await p.evaluate(c => { window.E = new FilmEngine(document.getElementById("c"), c); window.F = {}; }, rd("common.json"));
  const seen = new Set();
  for (const j of J.jobs) {
    if (!seen.has(j.film)) { seen.add(j.film); await p.evaluate(([k, d]) => { F[k] = d; }, [j.film, rd(j.film.replace("@", "-") + ".json")]); }
    const r = await p.evaluate(async ([s, j]) => {
      const a = Uint8Array.from(atob(s), c => c.charCodeAt(0)); let i = 0; const im = await FilmEngine.decode(new Blob([a])); E.rnd = () => j.u[i++ % j.u.length];
      E.par = { ev: 0, over: 0, push: 0, k: 1, grain: 0, format: "35mm", light: "auto", ...j.par };
      E.f = null; const t0 = performance.now(); E.photo(im, FilmEngine.exif(a.buffer), j.size); const t1 = performance.now(); E.film(F[j.film]); E.pixels(); const t2 = performance.now();
      E.update({ ev: j.par.ev || 0 }); const q = E.pixels(), t3 = performance.now(); let o = ""; for (let k = 0; k < q.length; k += 32768) o += String.fromCharCode.apply(null, q.subarray(k, k + 32768));
      return { w: E.w, h: E.h, lamps: E.lamps, day: E.day, light: E.light, space: im.space, ms: [t1 - t0, t2 - t1, t3 - t2].map(Math.round), px: btoa(o) };
    }, [fs.readFileSync(j.photo).toString("base64"), j]);
    fs.writeFileSync(j.out, Buffer.from(r.px, "base64")); delete r.px; fs.writeFileSync(j.out + ".json", JSON.stringify(r)); console.log(path.basename(j.out), JSON.stringify(r));
  }
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
