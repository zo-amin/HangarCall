// Aircraft predictive maintenance advisor: decision model (JavaScript port of pm_model.py / da_core.py).
// Notation: Howard & Abbas, Foundations of Decision Analysis. Money in $ thousands; value x = -cost.
(function (root) {
  const STATES = ["Healthy", "Degraded", "NearFailure"];

  // Estimated from NASA C-MAPSS FD001 + FD003 (see estimate_from_nasa.py / data/estimates.json)
  const NASA = {
    prior: { Healthy: 0.19015280135823429, Degraded: 0.48081494057724955, NearFailure: 0.32903225806451614 },
    pStrong: { Healthy: 0.20284697508896798, Degraded: 0.6382228490832158, NearFailure: 0.9989701338825953 },
    pWorse: { Healthy: 0.03558718861209965, Degraded: 0.5655853314527504, NearFailure: 0.9855907780979827 },
    rul: { Healthy: [83, 100, 139], Degraded: [35, 53, 74], NearFailure: [3, 15, 28] },
  };

  function defaults() {
    return {
      prior: { ...NASA.prior }, pStrong: { ...NASA.pStrong }, pWorse: { ...NASA.pWorse }, rul: NASA.rul,
      pBore: { Healthy: 0.05, Degraded: 0.6, NearFailure: 0.9 },     // assumption
      toCheck: 60, monCycles: 20,
      cReplace: 1500, cAog: 150, cBore: 15, cBoreDelay: 40, cMonitor: 10, cIfsd: 3500,
      pSerious: 1e-3, pax: 180, usdPerMM: 13.7,
    };
  }

  const safetyCost = p => p.pSerious * 1e6 * p.pax * p.usdPerMM / 1000;

  // {RUL < c | H,&} from the 10-50-90 equal-areas shortcut (Ch. 35)
  function pFail(p, h, c) {
    const w = [0.25, 0.5, 0.25];
    return p.rul[h].reduce((s, v, i) => s + (v < c ? w[i] : 0), 0);
  }

  // Tree reversal (Ch. 6-7): returns [{signal|&}, {H|signal,&}]
  function posterior(belief, likYes, yes) {
    const j = {};
    let pre = 0;
    for (const h of STATES) {
      const l = yes ? likYes[h] : 1 - likYes[h];
      j[h] = l * (belief[h] || 0);
      pre += j[h];
    }
    const post = {};
    for (const h of STATES) post[h] = pre > 0 ? j[h] / pre : 0;
    return [pre, post];
  }

  // Nodes: number | {c:[[p,node],...]} chance | {d:{alt:node}} decision
  function rollback(node, rho) {
    const u = x => (rho === Infinity ? x : -Math.exp(-x / rho));
    const ui = v => (rho === Infinity ? v : -rho * Math.log(-v));
    const go = n => {
      if (typeof n === "number") return { u: u(n), best: null };
      if (n.c) return { u: n.c.reduce((s, [pr, ch]) => s + (pr > 0 ? pr * go(ch).u : 0), 0), best: null };
      let best = null, bu = -Infinity;
      for (const [a, ch] of Object.entries(n.d)) { const r = go(ch).u; if (r > bu) { bu = r; best = a; } }
      return { u: bu, best };
    };
    const r = go(node);
    return { ce: ui(r.u), best: r.best };
  }

  function flyNode(p, belief, cycles, sunk, cond) {
    const fc = p.cIfsd + safetyCost(p);
    return { c: STATES.map(h => {
      const q = cond ? condFail(p, h, cond, cycles) : pFail(p, h, cycles);
      return [belief[h] || 0, { c: [[q, -(sunk + fc)], [1 - q, -sunk]] }];
    }) };
  }
  function condFail(p, h, start, end) {
    const s = 1 - pFail(p, h, start);
    return s <= 0 ? 0 : (pFail(p, h, end) - pFail(p, h, start)) / s;
  }
  const replaceNode = (p, sunk) => -(sunk + p.cReplace + p.cAog);

  function boreNode(p, belief, free) {
    const sunk = free ? 0 : p.cBore + p.cBoreDelay;
    return { c: [true, false].map(yes => {
      const [pre, post] = posterior(belief, p.pBore, yes);
      return [pre, { d: { replace: replaceNode(p, sunk), fly: flyNode(p, post, p.toCheck, sunk) } }];
    }) };
  }

  function monitorNode(p, belief) {
    const n = p.monCycles, sunk = p.cMonitor, fc = p.cIfsd + safetyCost(p);
    const surv = {};
    let z = 0;
    for (const h of STATES) { surv[h] = (belief[h] || 0) * (1 - pFail(p, h, n)); z += surv[h]; }
    for (const h of STATES) surv[h] = z > 0 ? surv[h] / z : 0;
    const after = { c: [true, false].map(yes => {
      const [pre, post] = posterior(surv, p.pWorse, yes);
      return [pre, { d: { replace: replaceNode(p, sunk), fly: flyNode(p, post, p.toCheck, sunk, n) } }];
    }) };
    return { c: STATES.map(h => {
      const q = pFail(p, h, n);
      return [belief[h] || 0, { c: [[q, -(sunk + fc)], [1 - q, after]] }];
    }) };
  }

  const ALTS = ["replace", "borescope", "monitor", "fly"];
  function tree(p, belief, allow, freeBore) {
    const d = {};
    if (allow.includes("replace")) d.replace = replaceNode(p, 0);
    if (allow.includes("borescope")) d.borescope = boreNode(p, belief, freeBore);
    if (allow.includes("monitor")) d.monitor = monitorNode(p, belief);
    if (allow.includes("fly")) d.fly = flyNode(p, belief, p.toCheck, 0);
    return { d };
  }

  function evaluate(p, rho, strong) {
    const [pStrongAll, belief] = posterior(p.prior, p.pStrong, strong);
    const full = rollback(tree(p, belief, ALTS), rho);
    const ce = {};
    for (const a of ALTS) ce[a] = rollback(tree(p, belief, [a]), rho).ce;
    const noInfo = rollback(tree(p, belief, ["replace", "fly"]), rho).ce;
    const withBore = rollback(tree(p, belief, ["replace", "fly", "borescope"], true), rho).ce;
    const clair = rollback({ c: STATES.map(h => {
      const q = pFail(p, h, p.toCheck), fc = p.cIfsd + safetyCost(p);
      return [belief[h], { d: { replace: replaceNode(p, 0), fly: { c: [[q, -fc], [1 - q, 0]] } } }];
    }) }, rho).ce;
    const noMon = rollback(tree(p, belief, ["replace", "fly", "borescope"]), rho).ce;
    const mmFly = STATES.reduce((s, h) => s + belief[h] * pFail(p, h, p.toCheck), 0) * p.pSerious * 1e6;
    return { best: full.best, ce: full.ce, ceByAlt: ce, valueBore: withBore - noInfo, voc: clair - noInfo,
             valueMonitor: full.ce - noMon, belief, pSignal: strong ? pStrongAll : pStrongAll, mmFly };
  }

  root.PM = { STATES, ALTS, NASA, defaults, evaluate, posterior, pFail, rollback, safetyCost };
  if (typeof module !== "undefined") module.exports = root.PM;
})(typeof window !== "undefined" ? window : globalThis);
