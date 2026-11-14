'use strict';
const form = document.querySelector('#search-form');
const query = document.querySelector('#query');
const results = document.querySelector('#results');
const statusText = document.querySelector('#status');
const error = document.querySelector('#error');
const empty = document.querySelector('#empty');
const submit = document.querySelector('#submit');
const section = document.querySelector('.results-section');
const scoreHelp = document.querySelector('#score-help');
const explanations = {
  visual: 'Visual matches the scene, objects and appearance of a photograph.',
  caption: 'Caption matches the meaning of the descriptions already in your index.',
  hybrid: 'Hybrid combines visual and caption rankings.'
};

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function safePhotoUrl(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}

function render(photo, index, scoreType) {
  const card = element('article', 'photo');
  const url = safePhotoUrl(photo.photoprism_url);
  const photoLink = element(url ? 'a' : 'div', 'photo-link');
  if (url) {
    photoLink.href = url; photoLink.target = '_blank'; photoLink.rel = 'noopener noreferrer';
    photoLink.setAttribute('aria-label', 'Open ' + (photo.title || photo.filename || 'photo') + ' in PhotoPrism');
  }
  const preview = element('div', 'preview');
  const img = element('img');
  img.src = '/api/thumbnail/' + encodeURIComponent(photo.id);
  img.alt = photo.title || photo.filename || 'Matching photo';
  img.loading = index < 4 ? 'eager' : 'lazy'; img.decoding = 'async';
  img.width = 640; img.height = 480;
  img.addEventListener('error', () => { img.src = '/static/unavailable.svg'; }, {once: true});
  preview.append(img, element('span', 'rank', String(index + 1).padStart(2, '0')));
  photoLink.append(preview);
  card.append(photoLink, element('h3', '', photo.title || photo.filename || 'Untitled photo'));
  if (photo.filename) card.append(element('p', 'filename', photo.filename));
  if (photo.folder) card.append(element('p', 'folder', photo.folder));
  if (photo.caption) {
    const caption = element('details');
    caption.append(element('summary', '', 'Read caption'), element('p', 'caption', photo.caption));
    card.append(caption);
  }
  const scores = element('div', 'scores');
  if (scoreType === 'rrf') scores.append(element('span', '', 'Fusion ' + photo.score.toFixed(5)));
  for (const [mode, score] of Object.entries(photo.scores)) {
    scores.append(element('span', '', mode.charAt(0).toUpperCase() + mode.slice(1) + ' ' + score.toFixed(4)));
  }
  card.append(scores);
  if (url) {
    const open = element('a', 'open', 'Open in PhotoPrism \u2197');
    open.href = url; open.target = '_blank'; open.rel = 'noopener noreferrer'; card.append(open);
  }
  const info = element('details');
  info.append(element('summary', '', 'Photo reference'), element('p', '', 'UID: ' + (photo.uid || 'unavailable')));
  card.append(info);
  return card;
}

form.addEventListener('change', () => {
  document.querySelector('#mode-help').textContent = explanations[new FormData(form).get('mode')];
});
document.querySelectorAll('[data-query]').forEach(button => button.addEventListener('click', () => {
  query.value = button.dataset.query; form.requestSubmit();
}));

let generation = 0;
let currentController;
form.addEventListener('submit', async event => {
  event.preventDefault();
  const value = query.value.trim();
  if (!value) { query.focus(); return; }
  currentController?.abort();
  const controller = new AbortController(); currentController = controller;
  const thisGeneration = ++generation;
  const timeout = setTimeout(() => controller.abort(), 100000);
  const data = new FormData(form);
  error.hidden = true; empty.hidden = true; scoreHelp.hidden = true;
  results.replaceChildren(); section.setAttribute('aria-busy', 'true');
  submit.disabled = true; submit.textContent = 'Searching...';
  statusText.textContent = 'Looking through your library...';
  document.querySelector('#results-title').textContent = 'Search results';
  try {
    const response = await fetch('/api/search', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: value, mode: data.get('mode'), limit: Number(data.get('limit'))}),
      signal: controller.signal
    });
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Search could not be completed. Check your query and try again.');
    if (thisGeneration !== generation) return;
    body.results.forEach((photo, index) => results.append(render(photo, index, body.score_type)));
    statusText.textContent = body.results.length + ' results / ' + body.mode + ' / ' + (body.elapsed_ms / 1000).toFixed(1) + 's';
    scoreHelp.textContent = body.score_type === 'rrf'
      ? 'Ranked by reciprocal rank fusion. Visual and caption similarities are shown separately; scores are not probabilities.'
      : 'Ranked by cosine similarity. Compare the order within this search; scores are not probabilities.';
    scoreHelp.hidden = body.results.length === 0;
    if (!body.results.length) {
      empty.hidden = false;
      empty.querySelector('p').textContent = 'No indexed photos matched this search.';
      empty.querySelector('small').textContent = 'Try another description or search mode.';
    }
  } catch (failure) {
    if (thisGeneration !== generation) return;
    statusText.textContent = 'Search unavailable';
    error.textContent = failure.name === 'AbortError'
      ? 'The search took too long. Try again, or use a single search mode.'
      : failure.message;
    error.hidden = false;
  } finally {
    clearTimeout(timeout);
    if (thisGeneration === generation) {
      section.setAttribute('aria-busy', 'false'); submit.disabled = false;
      submit.replaceChildren(document.createTextNode('Search photos '), element('span', '', '\u2192'));
    }
  }
});

fetch('/api/status').then(async response => {
  if (!response.ok) throw new Error();
  const body = await response.json();
  document.querySelector('#library-status').textContent = body.photos + ' indexed photos / read-only';
}).catch(() => { document.querySelector('#library-status').textContent = 'Library status unavailable'; });
