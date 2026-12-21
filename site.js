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

function choose(group,fn){
 const buttons=[...document.querySelectorAll('[data-group="'+group+'"] button')];
 buttons.forEach((btn,i)=>btn.onclick=()=>{
   buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
   fn(i,btn.textContent);
 });
}
function switchFilm(selector,file,label,resume=!motion.matches){
 const v=document.querySelector(selector);
 if(!v.paused){pausedByPage.add(v);v.pause()}
 v.poster='media/'+file+'.webp';
 v.src='media/'+file+'.mp4';
 v.setAttribute('aria-label',label);
 v.preload='auto';v.load();
 if(resume)v.play().catch(()=>{});
}
choose('floor',(_,label)=>switchFilm('.floors video','floor_'+label,'Elevator · '+label));
for(const block of document.querySelectorAll('.trace')){
 const v=block.querySelector('video'),out=block.querySelector('output');
 const ctx=block.querySelector('canvas').getContext('2d'),values=measurements[block.dataset.name];
 const y=x=>120-x/Math.max(...values)*100;
 function draw(){
   const index=Math.min(values.length-1,Math.round(v.currentTime*30));
   ctx.clearRect(0,0,900,140);
   for(const [n,color] of [[values.length-1,'#ccc3e0'],[index,'#6443b9']]){
     ctx.strokeStyle=color;ctx.lineWidth=5;ctx.beginPath();
     for(let i=0;i<=n;i++)ctx.lineTo(i*899/(values.length-1),y(values[i]));
     ctx.stroke();
   }
   ctx.fillStyle='#6443b9';ctx.beginPath();ctx.arc(index*899/(values.length-1),y(values[index]),8,0,7);ctx.fill();
   out.textContent=values[index].toFixed(2)+' '+block.dataset.unit;
 }
 v.addEventListener('timeupdate',draw);draw();
}
choose('variations',(i,label)=>{
 const bag=i===0;
 const rows=measurements.layouts.slice((i-1)*4,i*4);
 const names=bag?['20 cm','25 cm','30 cm']:rows.map(([x,y,a])=>x+' / '+y+' / '+a+'°');
 const labels=document.querySelector('#variantLabels');
 labels.replaceChildren(...names.map(name=>{const span=document.createElement('span');span.textContent=name;return span}));
 document.querySelector('#layoutIntro').textContent=bag?'A single bag lift becomes three motor demonstrations. As the handle moves lower, G1 must bend farther before it closes its fingers.':'Starting from one press of button 5, we shift and rotate the panel. Compare how the wrist changes direction while the feet stay planted.';
 document.querySelector('#legend').textContent=bag?'Total height including handles · independent motor replays':'Forward / left (cm) / yaw · guided layout replays';
 document.querySelector('#variants').classList.toggle('panels',!bag);
 switchFilm('#variants',bag?'sizes':'press'+(i-1),label);
});
const transfers=[
 ['mini','Guided replay',document.querySelector('#motionNote').textContent],
 ['drop','Kinematic reference','Compare the step and the reach as the lid opens. The object follows a prescribed trajectory in this reference.'],
 ['panel','Guided replay','The target is the fifth floor. The simulated spring returns the button after the fingertip withdraws.'],
 ['turn','Kinematic fit','Both views use the same reference bin trajectory. Across 269 frames, the 29-joint G1 fit averages 2.5 cm error over 17 body and palm targets and 0.7 cm at the palms. This comparison measures pose alignment only.']
];
const poseLayer=document.querySelector('#poseLayer');
let pairIndex=0;
function showPair(resume){
 const [key,kind,note]=transfers[pairIndex];
 const animated=key==='turn';
 const on=poseLayer.checked&&!animated;
 poseLayer.closest('label').hidden=animated;
 const viewer=document.querySelector('.widepair');
 viewer.classList.toggle('active',on);
 viewer.classList.toggle('animated',animated);
 const label=document.querySelector('[data-group=pairs] [aria-pressed=true]').textContent;
 const origin=animated?'HOI animation':on?'Human video · Body joints':'Human video';
 document.querySelector('#originLabel').textContent=origin;
 document.querySelector('#targetLabel').textContent=(animated?'G1 · ':'G1 + O6 · ')+kind;
 document.querySelector('#motionNote').textContent=note;
 switchFilm('.widepair video',(on?'track-':'demo-')+key,label+' · '+origin+' and G1',resume);
}
choose('pairs',i=>{if(i!==pairIndex){pairIndex=i;showPair()}});
poseLayer.onchange=()=>{
 const video=document.querySelector('.widepair video');
 const time=video.currentTime,paused=video.paused;
 showPair(!paused);
 if(time>0)video.currentTime=time;
};
