/* Linked views for the full-size experiment. */
(() => {
 const list = (n, f) => Array.from({length:n}, (_, i) => f(i));
 const fmt = n => n.toLocaleString('en-US');
 const pc = n => (100*n).toFixed(1)+'%';
 const ink = ['#244de9','#a2402d'];
 const palette = ['#274de1','#c34d30','#00816f','#8e4595','#795817','#182037'];
 const clock = $('clock');
 const metric = $('color');
 const categories = ['Equal amplitudes', 'Rising amplitudes'];
 const limit = 1+Math.max(...study.flatMap(a=>[...a.truth,...a.wave.map(w=>Math.max(...w.map(Math.abs)))].map(Math.abs)));
 const line = (v, col, dash='') => '<path fill="none" stroke="'+col+'" stroke-width="1.75" stroke-dasharray="'+dash+'" d="'+v.map((x,j)=>(j?'L':'M')+(j*540/199).toFixed(2)+' '+(84-x*80/limit).toFixed(2)).join('')+'"/>';
 $('pairs').innerHTML = study.map((a,i)=>`<figure>
   <div class="row"><h3>${categories[i]}</h3><small>${i?'A = k / 50':'A = 1'}</small></div>
   <div class="matrix"><div class="labels">${list(10,j=>'<span>'+(50-j*5)+'</span>').join('')}</div>
   <div class="map"><canvas width="801" height="200" id="heat${i}" role="img" aria-label="${categories[i]} over 80000 training steps"></canvas><div class="cursor" id="pin${i}"></div></div></div>
   <div class="tickline"><span>0</span><span>20k</span><span>40k</span><span>60k</span><span>80k</span></div>
   <svg class="wave" viewBox="0 0 540 168" id="wave${i}" role="img" aria-label="Example prediction versus target"></svg>
   <div class="row readouts"><span class="readout" id="status${i}"></span><small id="loss${i}"></small></div>
 </figure>`).join('');
 function paint() {
   const colors = [[28,38,69],[75,110,245],[166,248,219]];
   study.forEach((a,i)=>{
     const ctx = $('heat'+i).getContext('2d');
     ctx.fillStyle='#111622';
     ctx.fillRect(0,0,801,200);
     a[metric.value].forEach((row,t)=>row.forEach((v,k)=>{
       const u = Math.min(2*v,2), left = u<1?0:1;
       const rgb = colors[left].map((p,j)=>Math.round(p+(u-left)*(colors[left+1][j]-p)));
       ctx.fillStyle='rgb('+rgb.join(',')+')';
       ctx.fillRect(t,(9-k)*20,1,19);
     }));
   });
   $('hint').textContent = metric.value==='ratio' ?
    'Brightness shows mean recovered amplitude relative to the target. Follow the bright region from low to high frequencies. Color saturates at 100%.' :
    'Brightness shows the fraction of runs whose complex coefficient is within 20% of the target at this step. A phase shift can turn a bright cell dark.';
 }
 function refresh() {
   const t = +clock.value;
   clock.setAttribute('aria-valuetext',fmt(100*t)+' updates');
   $('counter').textContent=fmt(t*100)+' / 80,000';
   study.forEach((a,i)=>{
     const r = a[metric.value][t];
     $('wave'+i).innerHTML='<path d="M0 84 H540" stroke="#39415a"/>'+line(a.truth,'#b8c1d6','4 3')+line(a.wave[t],'#96edd1');
     $('pin'+i).style.left=(t/8)+'%';
     $('status'+i).textContent='k=5 '+pc(r[0])+'　k=50 '+pc(r[9]);
     $('loss'+i).textContent='Mean MSE '+a.loss[t].toFixed(4);
   });
 }
 let interval;
 function pause(){
   clearInterval(interval);interval=null;$('run').textContent='▶ Play';
 }
 $('run').onclick=()=>{
   if(interval)return pause();
   stop();
   if(+clock.value===800)clock.value=0;
   refresh();$('run').textContent='Ⅱ Pause';
   interval=setInterval(()=>{
     clock.value=+clock.value+5;refresh();if(+clock.value>=800)pause()
   },100);
 };
 $('play').addEventListener('click',pause);
 metric.onchange=()=>{paint();refresh()};
 clock.oninput=()=>{pause();refresh()};
 for(const c of document.querySelectorAll('#compare canvas')){
   c.onclick=e=>{pause();clock.value=Math.round(800*e.offsetX/c.offsetWidth);refresh()};
 }
 paint();refresh();
 $('fullRows').innerHTML=list(10,i=>'<tr><td>'+(i+1)*5+'</td>'+study.map(a=>'<td>'+(a.first[i]<0?'—':fmt(a.first[i]))+'</td><td>'+a.stable[i]+'/10</td>').join('')+'</tr>').join('');
 const [a,b]=study;
 $('early').textContent='After 10,000 updates, the equal-amplitude networks recovered '+pc(a.ratio[100][0])+' of k = 5 and '+pc(a.ratio[100][9])+' of k = 50 on average. Under rising amplitudes the corresponding values were '+pc(b.ratio[100][0])+' and '+pc(b.ratio[100][9])+'.';
 $('late').textContent='At 80,000 updates the mean k = 50 ratios were '+pc(a.ratio[800][9])+' and '+pc(b.ratio[800][9])+'. By then, '+a.stable[9]+' of 10 equal and '+b.stable[9]+' of 10 rising runs had passed our phase-aware test at k = 50.';
 function chart(id, curves, log, colors) {
   const vals = curves.map(arr=>log?arr.map(v=>Math.log10(Math.max(1e-9,v))):arr);
   const lo = log?Math.floor(Math.min(...vals.flat())):0;
   const hi = Math.ceil(Math.max(...vals.flat()));
   const y = v => 214-190*(v-lo)/(hi-lo);
   const label = (x,y,s,align='end')=>`<text x="${x}" y="${y}" font-family="Arial" font-size="14" fill="#4a5363" text-anchor="${align}">${s}</text>`;
   const n=log?hi-lo:4;
   let html=list(n+1,i=>{
     const v=lo+i*(hi-lo)/n;
     return label(62,y(v)+4,log?'1e'+v:Number(v.toFixed(2)))+`<path stroke="#cbd1cf" d="M70 ${y(v)}H476"/>`;
   }).join('');
   html+=list(5,i=>label(70+i*101.5,238,i?i*20+'k':'0','middle')).join('');
   vals.forEach((arr,i)=>{
     html+=`<path fill="none" stroke="${colors[i]}" stroke-width="1.55" stroke-linejoin="round" d="${arr.map((v,j)=>(j?'L':'M')+(70+j*406/800).toFixed(2)+' '+y(v).toFixed(2)).join('')}"/>`;
   });
   $(id).innerHTML=html;
 }
 function lossChart(){
   const relative = $('scale').getAttribute('aria-pressed')==='true';
   const data = study.map((s,i)=>s.loss.map(v=>v/(relative?[5,1.925][i]:1)));
   chart('lossChart',data,true,ink);
   $('scale').textContent=relative?'Show raw MSE':'Normalize by energy';
   $('lossCaption').textContent=(relative?'Energy-normalized MSE':'Training MSE')+' on a log scale. Final means: '+data.map(d=>d[800].toPrecision(3)).join(' (equal) and ')+' (rising).';
 }
 $('scale').onclick=()=>{$('scale').setAttribute('aria-pressed',String($('scale').getAttribute('aria-pressed')!=='true'));lossChart()};
 $('normKey').innerHTML=palette.map((col,i)=>'<b style="color:'+col+'">L'+(i+1)+'</b>').join('　');
 function normChart(){chart('normChart',list(6,i=>study[+$('normMode').value].norms.map(row=>row[i])),false,palette)}
 $('normMode').onchange=normChart;
 lossChart();normChart();
})();
