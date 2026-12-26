const $=id=>document.getElementById(id), K=[2,4,8,16];
function path(a,w,mid,scale,color,dash='',offset=0,fill='none'){
 let d=a.map((v,i)=>(i?'L':'M')+(offset+i*w/127).toFixed(2)+' '+(mid-v*scale).toFixed(2)).join('');
 if(fill!='none')return '<path d="'+d+' L'+(offset+w)+' 440 L'+offset+' 440Z" fill="'+fill+'"/><path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="2"/>';
 return '<path d="'+d+'" stroke="'+color+'" stroke-width="2" stroke-dasharray="'+dash+'" fill="'+fill+'"/>'
}
$('poster').innerHTML=Array.from({length:42},(_,i)=>path(runs[0].f[Math.round(120*(i/41)**2)][3],432,41+i*7.5,17,i==41?'#161820':'#244de9','',95-i*2,'#f7f6f0')).join('');
const grid=w=>[1,2,3,4,5].map(i=>'<path stroke="#858fa4" opacity=".25" d="M0 '+(i*40+10)+'h'+w+'"/>').join('');
function draw(){
 const r=runs[+$('mode').value + +$('seed').value], [t,e,b,z]=r.f[$('time').value];
 $('steps').textContent='Step '+t+' / 6000';$('err').textContent='MSE '+e.toFixed(4);
 $('meta').textContent='Seed '+r.seed+' / A16 = '+r.boost;
 $('graph').innerHTML=grid(680)+path(r.y,680,130,24,'#adb3c0','6 5')+path(z,680,130,24,'#91afff');
 $('bars').innerHTML=b.map((v,i)=>'<div class="row">k = '+K[i]+'<span>'+(v*100).toFixed(1)+'%</span></div><div class="bar"><div style="width:'+Math.min(100,v*80)+'%"></div></div>').join('');
}
let timer;
function stop(){clearInterval(timer);timer=null;$('play').textContent='▶ Play'}
$('play').onclick=()=>{if(timer)return stop();if(+$('time').value===120)$('time').value=0;draw();$('play').textContent='Ⅱ Pause';timer=setInterval(()=>{$('time').value++;draw();if(+$('time').value===120)stop()},100)};
$('reset').onclick=()=>{stop();$('time').value=0;draw()};
for(let key of ['time','mode','seed'])$(key).oninput=()=>{stop();draw()};
draw();
const parts=K.map(k=>{let y=runs[0].y;return y.map((_,i)=>y.reduce((s,v,j)=>s+v*Math.cos(2*Math.PI*k*(i-j)/128)/64,0))});
function mix(){let a=runs[0].y.map((_,i)=>parts.reduce((s,p,j)=>s+(buttons[j].ariaPressed==='true'?p[i]:0),0));$('sum').innerHTML=grid(600)+path(a,600,130,29,'#244de9')}
const buttons=K.map(k=>{let b=document.createElement('button');b.ariaPressed='true';b.textContent='k = '+k;b.onclick=()=>{b.ariaPressed=String(b.ariaPressed!=='true');mix()};document.querySelector('.chips').append(b);return b});mix();
$('pilotRows').innerHTML=runs.map(r=>'<tr><td>'+(r.boost===1?'Equal':'Double')+' / '+r.seed+'</td>'+K.map((_,i)=>'<td>'+(r.f.find(f=>f[2][i]>=.8)?.[0]??'—')+'</td>').join('')+'</tr>').join('');
