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
  document.querySelector('#hardware video')?.pause();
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
 ['drop','Kinematic reference','Watch the foot press the pedal as the hand reaches over the bin. The lid follows its prescribed path in this motion reference.'],
 ['panel','Guided replay','The target is the fifth floor. The simulated spring returns the button after the fingertip withdraws.'],
 ['camera','Guided replay','At half speed, compare the source animation, G1 and the O6 hand from left to right. The left hand lifts the camera 5.6 cm and sets it back on the table before letting go.']
];
const poseLayer=document.querySelector('#poseLayer');
let pairIndex=0;
function showPair(resume){
 const [key,kind,note]=transfers[pairIndex];
 const animated=key==='camera';
 const hasOverlay=key==='mini'||key==='panel';
 const on=poseLayer.checked&&hasOverlay;
 poseLayer.closest('label').hidden=!hasOverlay;
 const viewer=document.querySelector('.widepair');
 viewer.classList.toggle('active',on);
 viewer.classList.toggle('animated',animated);
 const label=document.querySelector('[data-group=pairs] [aria-pressed=true]').textContent;
 const origin=animated?'HOI · 0.5×':on?'Human video · Body joints':'Human video';
 document.querySelector('#originLabel').textContent=origin;
 document.querySelector('#targetLabel').textContent='G1 + O6 · '+kind;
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

// Keep the two real-robot views on one clock. The phone recording is evidence only,
// while the head camera is the policy observation stream.
for(const group of new Set([...document.querySelectorAll('video[data-sync-group]')].map(v=>v.dataset.syncGroup))){
  const clips=[...document.querySelectorAll('video[data-sync-group="'+group+'"]')];
  let syncing=false;
  const pausePeer=clip=>{if(!clip.paused){pausedByPage.add(clip);clip.pause()}};
  const align=(source,force=false)=>{
    if(syncing)return;
    syncing=true;
    for(const clip of clips){
      if(clip===source)continue;
      if(force||Math.abs(clip.currentTime-source.currentTime)>.08){
        try{clip.currentTime=source.currentTime}catch(_){/* metadata may not be ready */}
      }
    }
    syncing=false;
  };
  for(const clip of clips){
    clip.addEventListener('play',()=>{
      if(syncing)return;
      syncing=true;
      for(const peer of clips){
        if(peer===clip)continue;
        manualPause.delete(peer);
        try{peer.currentTime=clip.currentTime}catch(_){/* metadata may not be ready */}
        peer.play().catch(()=>{});
      }
      syncing=false;
    });
    clip.addEventListener('pause',()=>{
      if(syncing)return;
      syncing=true;for(const peer of clips)if(peer!==clip)pausePeer(peer);syncing=false;
    });
    clip.addEventListener('timeupdate',()=>align(clip));
    clip.addEventListener('seeking',()=>align(clip,true));
  }
  const clock=document.querySelector('#realPolicyClock');
  if(clock){
    const master=clips[0];
    master.addEventListener('timeupdate',()=>{
      const seconds=Math.floor(master.currentTime);
      const duration=master.duration?Math.floor(master.duration):0;
      clock.textContent='Shared clock · 0:'+String(seconds).padStart(2,'0')+' / 0:'+String(duration).padStart(2,'0');
    });
  }
}

// Keep the vertical execution record visually aligned with the horizontal pair
// on wide screens. On small screens it returns to its natural portrait size.
const statePairVideo=document.querySelector('.statePair video');
const independentRecordVideo=document.querySelector('.independentCard video');
function alignRealPolicyCards(){
  if(!statePairVideo||!independentRecordVideo)return;
  if(window.innerWidth<=800){
    independentRecordVideo.style.height='';
    independentRecordVideo.style.width='';
    return;
  }
  const height=statePairVideo.getBoundingClientRect().height;
  if(height>0){
    independentRecordVideo.style.height=height+'px';
    independentRecordVideo.style.width='auto';
  }
}
window.addEventListener('resize',alignRealPolicyCards);
statePairVideo?.addEventListener('loadedmetadata',alignRealPolicyCards);
independentRecordVideo?.addEventListener('loadedmetadata',alignRealPolicyCards);
window.addEventListener('load',alignRealPolicyCards);
alignRealPolicyCards();

const citeToggle = document.querySelector('#citeToggle');
const citation = document.querySelector('#citation');
const copyCitation = document.querySelector('#copyCitation');
citeToggle.addEventListener('click', () => {
  citation.hidden = !citation.hidden;
  citeToggle.setAttribute('aria-expanded', String(!citation.hidden));
  if (!citation.hidden) citation.scrollIntoView({block: 'nearest'});
});
let copyTimer;
copyCitation.addEventListener('click', async () => {
  const code = citation.querySelector('code');
  clearTimeout(copyTimer);
  try {
    await navigator.clipboard.writeText(code.textContent);
    copyCitation.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyCitation.textContent = 'Selected for copying';
  }
  copyTimer = setTimeout(() => { copyCitation.textContent = 'Copy BibTeX'; }, 2500);
});
