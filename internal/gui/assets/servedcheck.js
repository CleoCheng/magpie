// Which model answered each account (蛋仔 on Discord: many ChatGPT
// accounts, some answering as a weaker model under the name asked for).
// Only the backend's word says another model answered: its openai-model
// header, or the model the reply names (gateway/served_check.go). A
// reply's speed is told beside the provider's other accounts, as a
// speed: slow and right is not another model. The account rows read the
// calls already made, and send nothing; a check asks each account once,
// on the user's pick. It weighs nothing on the core.

// servedStats: each provider's read, and when, so a redraw asks again
// only after a minute. servedStatsCache / servedCheckCache expose the
// latest passive stats (including healthy accounts) and active check
// results to app.js's inline Codex intelligence badges.
const servedStats = {};
window.servedStatsCache ||= {};
window.servedCheckCache ||= {};
const tps = (n) => t("{n} tok/s", { n: Math.round(n) });

const markOf = (a) => {
  if (a.verdict === "moved") {
    return [t("Another model"), t("The backend said {served} answered {moved} of this account's latest {n} {model} requests", { served: a.served, moved: a.moved, n: a.latest, model: a.model })];
  }
  return [a.verdict === "slower" ? t("Slower") : t("Faster"), t("{model} wrote {tps} here and {others} on the other accounts, over {n} requests. Speed alone doesn't prove another model.", { model: a.model, tps: tps(a.tps), others: tps(a.others_tps), n: a.speed_n })];
};

// servedMarks puts a word on each of list's account rows that the calls
// made say answered as another model, or far slower or faster than the
// others; the title says what it rests on
window.servedMarks = async (list, p) => {
  let got = servedStats[p.id];
  if (!got || Date.now() - got.at > 60e3) {
    try { got = servedStats[p.id] = { at: Date.now(), data: await api("served/stats", { provider: p.id }) }; } catch { return; }
  }
  const by = {}, all = {};
  for (const a of got.data?.accounts || []) {
    const k = String(a.account).toLowerCase();
    (all[k] ||= []).push(a);
    if (!a.verdict) continue;
    // another model is the word; a speed only where none was moved
    if (!by[k] || a.verdict === "moved" && by[k][0].verdict !== "moved") by[k] = [a];
    else if ((a.verdict === "moved") === (by[k][0].verdict === "moved")) by[k].push(a);
  }
  window.servedStatsCache[p.id] = all;
  if (p.id === "codex" && window.refreshCodexIntel) {
    window.refreshCodexIntel(list, p);
    return;
  }
  for (const row of list.querySelectorAll(".acc[data-account-id]")) {
    row.querySelector(".served-mark")?.remove();
    const as = by[String(row.dataset.accountId).toLowerCase()];
    const who = row.querySelector(".acc-line > .acct-who");
    if (!as || !who) continue;
    const [word] = markOf(as[0]);
    const m = el("span", "served-mark " + (as[0].verdict === "moved" ? "moved" : "speed"));
    m.append(el("span", "sdot"), el("span", "sword", word));
    m.title = as.map((a) => markOf(a)[1]).join("\n");
    who.after(m);
  }
};

const said = (x) => {
  if (!x) return t("Testing…");
  if (!x.ok) return x.wrong ? t("Wrong answer") + " · " + ledTook(x.ms) : x.error || t("No answer");
  if (x.mode === "fingerprint") {
    const fp = x.detectedModel ? (x.confidence > 0 ? t("Fingerprint: {model} ({pct}%)", { model: x.detectedModel, pct: Math.round(x.confidence * 100) }) : t("Fingerprint: {model}", { model: x.detectedModel })) : "";
    return [x.moved ? (fp || t("Answered by {model}", { model: x.served })) : x.uncertain ? t("Uncertain") : t("Right"),
      !x.moved ? fp : "", x.samples > 0 ? t("Samples: {n}", { n: x.samples }) : "", ledTook(x.ms)].filter(Boolean).join(" · ");
  }
  return [x.moved ? t("Answered by {model}", { model: x.served }) : t("Right"), ledTook(x.ms),
    x.tps ? tps(x.tps) : "", x.unlike === "slower" ? t("slower than the others") : x.unlike === "faster" ? t("faster than the others") : ""].filter(Boolean).join(" · ");
};
const dot = (x) => "tdot " + (!x ? "wait" : !x.ok ? "bad" : (x.moved || x.uncertain) ? "warn" : "ok");

// checkServed asks model once on each of p's accounts that is on, three
// at a time, and lists what each was answered by, whether its answer was
// right, and how fast, in a menu under anchor
window.checkServed = async (p, model, anchor) => {
  const picks = (p.testPicks || []).filter((k) => k.note !== "Off");
  openProtoMenu(anchor, picks.map((k) => ({ v: k.id, literalName: true, name: k.name, note: "Testing…" })), null,
    () => {}, t("{model} on each account", { model }), "model-account-menu acct-tests served-tests");
  const menu = protoMenu;
  const show = (i, x) => {
    if (protoMenu !== menu) return;
    const note = menu.box.querySelectorAll(".pm-item .pm-note")[i];
    note?.replaceChildren(el("span", dot(x)), said(x));
  };
  picks.forEach((_, i) => show(i, null));
  let res;
  try { res = await api("served/check", { provider: p.id, model }); } catch (e) { return statusErr(e); }
  const xs = res?.accounts || [], of = (k) => xs.find((x) => String(x.account).toLowerCase() === String(k.id).toLowerCase());
  picks.forEach((k, i) => show(i, of(k) || { ok: false, error: t("No answer") }));
  delete servedStats[p.id];
  const cached = (window.servedCheckCache[p.id] ||= {});
  for (const x of xs) cached[String(x.account).toLowerCase()] = { ...x, model };
  const n = xs.length, moved = xs.filter((x) => x.ok && x.moved).length, bad = xs.filter((x) => !x.ok).length;
  if (!moved && !bad) return status(t("{model} answered right on each of {n} accounts, and no other model answered", { model, n }), "ok");
  const line = [moved ? t("{model} was answered by another model on {moved} of {n} accounts", { model, moved, n }) : "",
    bad ? t("{model} answered wrong or not at all on {bad} of {n} accounts", { model, bad, n }) : ""].filter(Boolean).join(" · ");
  status(line, "err", statusShown(line, 8000));
};

// runInlineServedCheck runs /api/served/check from the Accounts header toolbar
// for the provider's primary model and updates every account row's inline
// intelligence badge directly in place.
window.runInlineServedCheck = async (list, p, btn) => {
  if (!p || btn?.disabled) return;
  const model = p.models?.find((m) => m.on)?.id || p.models?.[0]?.id;
  if (!model) return statusErr(new Error(t("No model")));
  const label = btn?.querySelector("span");
  if (btn) {
    btn.disabled = true;
    btn.classList.add("busy");
    if (label) label.textContent = t("Checking…");
  }
  try {
    const res = await api("served/check", { provider: p.id, model });
    const xs = res?.accounts || [];
    const cached = (window.servedCheckCache[p.id] ||= {});
    for (const x of xs) cached[String(x.account).toLowerCase()] = { ...x, model };
    delete servedStats[p.id];
    const n = xs.length, moved = xs.filter((x) => x.ok && x.moved).length, bad = xs.filter((x) => !x.ok).length;
    if (list?.isConnected && p.id === "codex" && window.refreshCodexIntel) {
      window.refreshCodexIntel(list, p);
    } else if (list?.isConnected) {
      servedMarks(list, p);
    }
    if (!moved && !bad) status(t("{model} answered right on each of {n} accounts, and no other model answered", { model, n }), "ok");
    else {
      const line = [moved ? t("{model} was answered by another model on {moved} of {n} accounts", { model, moved, n }) : "",
        bad ? t("{model} answered wrong or not at all on {bad} of {n} accounts", { model, bad, n }) : ""].filter(Boolean).join(" · ");
      status(line, "err", statusShown(line, 8000));
    }
    refresh?.();
  } catch (e) {
    statusErr(e);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.classList.remove("busy");
      if (label) label.textContent = t("Check quality");
    }
  }
};
