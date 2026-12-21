// Voice choice: who sings, written into the description and into each sung section's tag, the
// way the training lyrics name the singer ("[Verse 1 - Whispered Female Vocal]"). Applying it
// again first takes out what it wrote before, so reused inputs do not collect copies.

const REGISTERS = {low: "deep", mid: "", high: "high"};
const TIMBRES = ["", "warm", "bright", "raspy", "breathy", "powerful", "soft", "smooth"];
const GENDERS = ["male", "female"];

const title = (text) => text.replace(/\b\w/g, (letter) => letter.toUpperCase());
const words = (...parts) => parts.filter(Boolean).join(" ");

// "deep raspy male vocal"
export function voicePhrase(voice) {
  return words(REGISTERS[voice.register] ?? "", voice.timbre, voice.gender, "vocal");
}

// The tag words this file can write, to find them again.
const alternatives = (list) => list.filter(Boolean).map(title).join("|");
const ONE = `(?:(?:${alternatives(Object.values(REGISTERS))}) )?(?:(?:${alternatives(TIMBRES)}) )?(?:${alternatives(GENDERS)}) Vocal`;
const TAG_NOTE = new RegExp(`(?:, | - )${ONE}(?: and ${ONE} Duet)?(?:, Choir Backing)?(?=\\])`);
const CAPTION_NOTE = /\s*(?:Lead vocal: one consistent .+ throughout, the same singer in every section\.|Vocals: a duet between voice A, .+, and voice B, .+\.|Vocals: .+ lead with a choir backing\.)$/;
const TAG = /^\[([^\]]*?)\]\s*$/;

const sectionName = (inside) => inside.split(/\s+-\s+/)[0].trim();

// Names of the sections that have sung lines, in order, each once: ["Verse 1", "Chorus", ...].
export function sungSections(lyrics) {
  const names = [];
  let current = null;
  for (const line of String(lyrics || "").split("\n")) {
    const tag = TAG.exec(line.trim());
    if (tag) { current = sectionName(tag[1]); continue; }
    if (current && line.trim() && !names.includes(current)) names.push(current);
  }
  return names;
}

// Verses alternate between the two voices, choruses and hooks are sung together.
export function defaultParts(names) {
  let verse = 0;
  return Object.fromEntries(names.map((name) => {
    if (/chorus|hook|refr/i.test(name)) return [name, "ab"];
    if (/verse|verso/i.test(name)) return [name, verse++ % 2 ? "b" : "a"];
    return [name, "a"];
  }));
}

export function stripVoices(caption, lyrics) {
  return {
    caption: String(caption || "").replace(CAPTION_NOTE, ""),
    lyrics: String(lyrics || "").split("\n").map((line) => TAG.test(line.trim()) ? line.replace(TAG_NOTE, "") : line).join("\n"),
  };
}

// setup: {mode: "auto"|"one"|"duet"|"choir", a: voice, b: voice, parts: {section: "a"|"b"|"ab"}}
export function applyVoices(caption, lyrics, setup) {
  // Automatic leaves the text as written, voice notes the person typed included.
  if (!setup || setup.mode === "auto" || !setup.a?.gender) return {caption, lyrics};
  const clean = stripVoices(caption, lyrics);
  const names = sungSections(clean.lyrics);
  const a = voicePhrase(setup.a), b = setup.b?.gender ? voicePhrase(setup.b) : a;
  const parts = {...defaultParts(names), ...(setup.parts || {})};
  const sentence = {
    one: `Lead vocal: one consistent ${a} throughout, the same singer in every section.`,
    duet: `Vocals: a duet between voice A, a ${a}, and voice B, a ${b}.`,
    choir: `Vocals: ${a} lead with a choir backing.`,
  }[setup.mode];
  if (!sentence) return clean;
  const note = (name) => {
    if (setup.mode === "duet") {
      const part = parts[name] || "a";
      return part === "ab" ? `${title(a)} and ${title(b)} Duet` : title(part === "b" ? b : a);
    }
    if (setup.mode === "choir" && /chorus|hook|refr/i.test(name)) return `${title(a)}, Choir Backing`;
    return title(a);
  };
  let current = null;
  const lines = clean.lyrics.split("\n");
  // Only sections with sung lines name a singer; instrumental passages keep their tags.
  const sung = new Set(names);
  const out = lines.map((line) => {
    const tag = TAG.exec(line.trim());
    if (!tag) return line;
    current = sectionName(tag[1]);
    if (!sung.has(current)) return line;
    const inside = tag[1].trim();
    return `[${inside}${inside.includes(" - ") ? ", " : " - "}${note(current)}]`;
  });
  const text = clean.caption.trimEnd();
  return {caption: text + (text ? " " : "") + sentence, lyrics: out.join("\n")};
}

// The Voice panel under the lyrics. `text(key)` gives its words; `changed()` runs on every edit.
export function setupVoice(panel, form, text, changed) {
  let setup = {mode: "auto", a: {gender: "male", register: "mid", timbre: ""}, b: {gender: "female", register: "mid", timbre: ""}, parts: {}};
  try { Object.assign(setup, JSON.parse(localStorage.getItem("voice-setup") || "{}"), {parts: {}}); } catch { /* keep defaults */ }
  const save = () => { try { localStorage.setItem("voice-setup", JSON.stringify({...setup, parts: {}})); } catch { /* no storage */ } };
  const make = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
  };
  const select = (value, options, set) => {
    const node = make("select");
    for (const [id, label] of options) node.append(make("option", {value: id, textContent: label}));
    node.value = value;
    node.onchange = () => { set(node.value); save(); render(); changed(); };
    return node;
  };
  const field = (label, control) => make("label", {}, make("span", {textContent: label}), control);
  const voiceFields = (key) => make("div", {className: "fields"},
    field(text(`voice.${key}.gender`), select(setup[key].gender, GENDERS.map((g) => [g, text(`voice.${g}`)]), (v) => { setup[key].gender = v; })),
    field(text("voice.register"), select(setup[key].register, Object.keys(REGISTERS).map((r) => [r, text(`voice.${r}`)]), (v) => { setup[key].register = v; })),
    field(text("voice.timbre"), select(setup[key].timbre, TIMBRES.map((m) => [m, text(`voice.timbre.${m || "any"}`)]), (v) => { setup[key].timbre = v; })));
  function render() {
    const body = [field(text("voice.mode"), select(setup.mode, ["auto", "one", "duet", "choir"].map((m) => [m, text(`voice.mode.${m}`)]), (v) => { setup.mode = v; }))];
    if (setup.mode !== "auto") body.push(voiceFields("a"));
    if (setup.mode === "duet") {
      body.push(voiceFields("b"));
      const names = sungSections(stripVoices("", form.elements.lyrics.value).lyrics);
      const parts = {...defaultParts(names), ...setup.parts};
      if (names.length) {
        body.push(make("p", {className: "group", textContent: text("voice.parts")}));
        body.push(make("div", {className: "fields"}, ...names.map((name) =>
          field(name, select(parts[name], [["a", text("voice.part.a")], ["b", text("voice.part.b")], ["ab", text("voice.part.ab")]], (v) => { setup.parts[name] = v; })))));
      } else {
        body.push(make("p", {className: "hint", textContent: text("voice.no_sections")}));
      }
    }
    if (setup.mode !== "auto") body.push(make("p", {className: "hint", textContent: text("voice.hint")}));
    panel.replaceChildren(...body);
  }
  // The duet's section list follows the lyrics as they are typed.
  let typed = 0;
  form.elements.lyrics.addEventListener("input", () => {
    clearTimeout(typed);
    if (setup.mode === "duet") typed = setTimeout(render, 600);
  });
  render();
  return () => setup;
}
