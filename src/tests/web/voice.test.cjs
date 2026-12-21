// The voice choice is written into the description and the sung sections' tags, once.
const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');
const { pathToFileURL } = require('node:url');

const load = () => import(pathToFileURL(path.resolve(__dirname, '../../web/voice.js')).href);

const lyrics = '[Intro - Piano]\n\n[Verse 1 - Piano Only]\nline one\n\n[Chorus]\nsing it\n\n[Guitar Solo]\n\n[Verse 2]\nline two\n\n[Chorus]\nsing it';
const male = { gender: 'male', register: 'low', timbre: 'raspy' };
const female = { gender: 'female', register: 'high', timbre: '' };

test('automatic leaves the text exactly as typed', async () => {
  const { applyVoices } = await load();
  const typed = '[Verse 1 - Male Vocal]\nla';
  assert.deepEqual(applyVoices('Rock', typed, { mode: 'auto', a: male }), { caption: 'Rock', lyrics: typed });
});

test('one singer is named in the description and in every sung section only', async () => {
  const { applyVoices, sungSections } = await load();
  assert.deepEqual(sungSections(lyrics), ['Verse 1', 'Chorus', 'Verse 2']);
  const out = applyVoices('Rock ballad.', lyrics, { mode: 'one', a: male });
  assert.equal(out.caption, 'Rock ballad. Lead vocal: one consistent deep raspy male vocal throughout, the same singer in every section.');
  assert.match(out.lyrics, /\[Verse 1 - Piano Only, Deep Raspy Male Vocal\]/);
  assert.match(out.lyrics, /\[Verse 2 - Deep Raspy Male Vocal\]/);
  assert.match(out.lyrics, /\[Intro - Piano\]\n/);
  assert.match(out.lyrics, /\[Guitar Solo\]\n/);
  // Applying again, or with another voice, replaces what was written before.
  assert.deepEqual(applyVoices(out.caption, out.lyrics, { mode: 'one', a: male }), out);
  const other = applyVoices(out.caption, out.lyrics, { mode: 'one', a: female });
  assert.ok(!/Raspy|raspy/.test(other.caption + other.lyrics));
  assert.match(other.lyrics, /\[Verse 1 - Piano Only, High Female Vocal\]/);
});

test('a duet alternates verses and sings choruses together unless told otherwise', async () => {
  const { applyVoices, stripVoices } = await load();
  const out = applyVoices('Pop', lyrics, { mode: 'duet', a: male, b: female, parts: { 'Verse 2': 'ab' } });
  assert.match(out.caption, /a duet between voice A, a deep raspy male vocal, and voice B, a high female vocal\.$/);
  assert.match(out.lyrics, /\[Verse 1 - Piano Only, Deep Raspy Male Vocal\]/);
  assert.match(out.lyrics, /\[Chorus - Deep Raspy Male Vocal and High Female Vocal Duet\]/);
  assert.match(out.lyrics, /\[Verse 2 - Deep Raspy Male Vocal and High Female Vocal Duet\]/);
  assert.deepEqual(stripVoices(out.caption, out.lyrics), { caption: 'Pop', lyrics });
});
