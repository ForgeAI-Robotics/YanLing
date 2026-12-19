const reel = document.querySelector('#reel');
const bar = document.querySelector('.transport');
const toggle = bar.querySelector('button');
const slider = bar.querySelector('input');
const watch = document.querySelector('#watch');
const dialog = document.querySelector('#cinema');
const film = dialog.querySelector('video');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const previews = [...document.querySelectorAll('.auto, #reel')];
const visible = new Set();
const manualPause = new Set();
const pausedByPage = new Set();

function updateClip(video) {
  const blocked = document.hidden || dialog.open || !visible.has(video);
  if (blocked && !video.paused) {
    pausedByPage.add(video);
    video.pause();
  } else if (!blocked && video.paused && !manualPause.has(video) &&
             !motion.matches && !navigator.connection?.saveData) {
    video.play().catch(() => {});
  }
}
function refresh() {
  previews.forEach(updateClip);
}
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const clip = entry.target;
    if (entry.intersectionRatio >= 0.18) visible.add(clip);
    else visible.delete(clip);
    updateClip(clip);
  }
}, {threshold: [0, 0.18]});
for (const clip of previews) {
  clip.addEventListener('pause', () => {
    if (!pausedByPage.delete(clip)) manualPause.add(clip);
  });
  clip.addEventListener('play', () => manualPause.delete(clip));
  observer.observe(clip);
}
document.addEventListener('visibilitychange', refresh);
motion.addEventListener('change', () => {
  if (motion.matches) previews.forEach(clip => clip.pause());
  else refresh();
});

bar.hidden = false;
function setButton() {
  toggle.setAttribute('aria-label', reel.paused ? 'Play overview' : 'Pause overview');
  toggle.querySelector('use').setAttribute('href', reel.paused ? '#play' : '#pause');
}
reel.addEventListener('play', setButton);
reel.addEventListener('pause', setButton);
toggle.addEventListener('click', () => {
  if (reel.paused) reel.play().catch(() => {});
  else reel.pause();
});
function progress() {
  reel.closest(".hero").classList.toggle("ending", reel.currentTime >= 28.6 && reel.currentTime < 32.85);
  if (!reel.duration) return;
  const seconds = Math.floor(reel.currentTime);
  const time = '0:' + String(seconds).padStart(2, '0');
  bar.querySelector('span').textContent = time;
  slider.value = Math.round(reel.currentTime / reel.duration * 1000);
  slider.style.setProperty('--played', slider.value / 10 + '%');
  slider.setAttribute('aria-valuetext', time);
}
reel.addEventListener('timeupdate', progress);
slider.addEventListener('input', () => {
  if (reel.duration) reel.currentTime = slider.value / 1000 * reel.duration;
  else reel.currentTime = slider.value / 30;
  progress();
});

watch.addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || !dialog.showModal) return;
  event.preventDefault();
  dialog.showModal();
  refresh();
  document.querySelector('.hardware video').pause();
  if (!film.src) film.src = watch.href;
  film.play().catch(() => {});
});
dialog.querySelector('button').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close();
});
dialog.addEventListener('close', () => {
  film.pause();
  film.currentTime = 0;
  refresh();
});

const stage = document.querySelector('#stage');
const chapters = document.querySelectorAll('#stages details');
for (const chapter of chapters) {
  chapter.addEventListener('toggle', () => {
    if (!chapter.open) return;
    for (const other of chapters) {
      if (other !== chapter) other.open = false;
    }
    const file = 'media/' + chapter.dataset.clip;
    if (stage.getAttribute('src') === file + '.mp4') return;
    if (!stage.paused) {
      pausedByPage.add(stage);
      stage.pause();
    }
    if (window.innerWidth <= 800 && stage.getBoundingClientRect().top < 0) {
      stage.scrollIntoView({block: "start"});
    }
    stage.poster = file + '.webp';
    stage.setAttribute('aria-label', chapter.querySelector('summary').textContent);
    stage.src = file + '.mp4';
    stage.load();
    updateClip(stage);
  });
}
