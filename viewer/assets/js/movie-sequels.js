(() => {
  'use strict';
  const source = document.getElementById('movie-sequels');
  const image = document.querySelector('.post-content img[src$="/movie-staying-power/original_sequel_pairs.png"]');
  const expand = image?.closest('a');
  const chart = expand?.closest('p');
  if (!source || !chart || !window.ResizeObserver) return;
  const data = JSON.parse(source.textContent);
  const modes = ['adjusted','unadjusted'];
  const urls = {adjusted:image.src, unadjusted:new URL(source.dataset.unadjusted,document.baseURI).href};
  const pairs = data.pairs.slice().sort((a,b)=>a.original.localeCompare(b.original));
  const colors = ['#225fc5','#007f72','#7251a0','#c64316'];
  const ink = '#102e48', muted = '#506981';
  const create = (tag,cls='',text='') => {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  };
  const span = (cls,text) => create('span',cls,text);
  const signed = (n,places=2) => n===0 ? '0' : (n>0?'+':'−')+Math.abs(n).toFixed(places);
  const capital = s => s[0].toUpperCase()+s.slice(1);
  const title = span('relevance-title');
  const heading = span('');
  const download = create('a','relevance-download');
  download.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
  title.append(heading,download);
  const subtitle = span('relevance-note');
  const header = span('peak-header');
  const toggle = span('peak-scale');
  toggle.setAttribute('role','group');
  toggle.setAttribute('aria-label','Sequel comparison');
  const buttons = modes.map(key=>{
    const button = create('button','',capital(key));
    button.type = 'button';
    button.onclick = () => {
      mode = key;
      hovered = null;
      draw();
    };
    toggle.append(button);
    return button;
  });
  header.append(create('strong','','Faster loss of sustained attention (Δk) ↑'),toggle);
  const stage = span('population-stage');
  const tip = span('population-tip');
  tip.setAttribute('aria-hidden','true');
  const axis = span('sequel-axis');
  axis.append(span('','← Longer hype'),span('','Difference in hype decay (Δλ per week)'),span('','Shorter hype →'));
  const summary = span('sequel-summary');
  summary.setAttribute('aria-live','polite');
  const note = span('relevance-note');
  const controls = span('population-controls');
  const select = create('select');
  select.setAttribute('aria-label','Find a pair by original movie');
  select.add(new Option('Find a movie pair…',''));
  for (const p of pairs) select.add(new Option(p.original,p.original));
  const details = span('population-details');
  details.setAttribute('aria-live','polite');
  controls.append(select,details);
  const credit = span('figure-credit');
  credit.append(span('','Google Trends · IMDb · The Numbers · BLS CPI · 25 pairs, 2004–2024'),
    create('strong','','stanichor.net · Dec 2026'));

  let mode = 'adjusted', selected, hovered, narrow, svg, marker;
  const positions = new Map();
  const values = p => 'Δλ '+signed(p[mode][0],3)+' per week   ·   Δk '+signed(p[mode][1],3);
  function draw() {
    narrow = stage.clientWidth < 625;
    const counts = [0,0,0,0];
    const left = narrow?40:54, top = 8, bottom = narrow?308:443;
    const X = x => narrow?40+(x+36/53)*238:414+x*530;
    const Y = y => bottom-(bottom-top)*(y+.2);
    const right = X(.6);
    for (const p of pairs) {
      const [l,k] = p[mode];
      const g = Number(l>0) + 2*Number(k<0);
      counts[g]++;
      positions.set(p,{x:X(l),y:Y(k),color:colors[g]});
    }
    const labels = counts.map(n=>(n||'No')+(n===1?' pair':' pairs'));
    heading.textContent = counts[0]+' of '+pairs.length+' sequels have longer hype and less staying power';
    subtitle.textContent = 'Each dot compares a first sequel with its original.'+(narrow?'':' Labels name the originals.');
    note.textContent = data[mode].note;
    buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(modes[i]===mode)));
    const url = urls[mode];
    expand.href = download.href = url;
    download.download = url.split('/').pop();
    download.title = 'Download '+mode+' chart as PNG';
    download.setAttribute('aria-label',download.title);
    expand.setAttribute('aria-label','Open full-size '+mode+' sequel chart');
    if (image.src!==url) image.src=url;
    const describe = labels[0]+' with longer hype and less staying power, '+labels[1]+' with both fading faster, '+
      labels[2]+' with both fading slower, '+labels[3]+' with shorter hype and more staying power.';
    image.alt = capital(mode)+' sequel differences. '+describe;
    const label = span('');
    label.append(create('strong','',capital(mode)+' estimate'),span('','90% credible interval'));
    summary.replaceChildren(label);
    data[mode].estimates.forEach(([low,mid,high],i)=>{
      const cell = span('');
      cell.append(span('',i?'Sustained attention (Δk)':'Hype (Δλ per week)'),
        create('strong','',signed(mid)+'   ['+signed(low)+', '+signed(high,Math.abs(high)<.005?3:2)+']'));
      summary.append(cell);
    });

    svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox',narrow?'0 0 360 336':'0 0 746 473');
    svg.setAttribute('role','img');
    svg.setAttribute('aria-label',image.alt);
    const add = (tag,attrs) => {
      const el = document.createElementNS(svg.namespaceURI,tag);
      for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
      svg.append(el);
      return el;
    };
    const line = (x1,y1,x2,y2,stroke,width=1)=>add('line',{x1,y1,x2,y2,stroke,'stroke-width':width});
    const text = (x,y,str,color=muted,size=narrow?12:13,anchor='start',weight=400) => {
      const el = add('text',{x,y,fill:color,'font-size':size,'text-anchor':anchor,
        'font-weight':weight,'dominant-baseline':'central'});
      el.textContent = str;
      return el;
    };
    add('rect',{x:left,y:top,width:X(0)-left,height:Y(0)-top,fill:'#edf4fd'});
    for (let i=-3;i<=3;i++) {
      const x = X(i/5);
      line(x,top,x,bottom+4,i?'#dfe8ef':'#7794af',i?1:1.35);
      text(x,bottom+16,signed(i/5,1),muted,undefined,'middle');
    }
    for (let i=-1;i<=4;i++) {
      const y = Y(i/5);
      line(left-4,y,right,y,i?'#dfe8ef':'#7794af',i?1:1.35);
      text(left-9,y,signed(i/5,1),muted,undefined,'end');
    }
    for (let i=0;i<4;i++) {
      const x = (i%2?X(0):left)+(narrow?7:14);
      const color = counts[i]?colors[i]:muted;
      if (i<2) {
        text(x,narrow?24:32,labels[i],color,narrow?14:17,'start',700);
        text(x,narrow?41:55,i?'Both fade faster':narrow?'Longer hype, faster fade':'Longer hype, faster long-term decay',
          color,narrow?11:13,'start',650);
      } else {
        const extra = i===2?'Both fade slower':'Shorter hype, slower decay';
        text(x,bottom-15,labels[i]+(counts[i]&&!narrow?'   ·   '+extra:''),color,narrow?12:13,'start',700);
      }
    }
    if (!narrow) {
      for (const p of pairs) {
        const label = data[mode].layout[p.title];
        if (!label) continue;
        const [x,y,align] = label;
        const pt = positions.get(p);
        line(pt.x,pt.y,x-27+(align==='right'?5:-5),y-119,muted);
        const t = text(x-27,y-119,p.title,ink,13,align==='right'?'end':'start',650);
        t.setAttribute('data-pair',p.original);
      }
    }
    for (const [p,pt] of positions) {
      add('circle',{cx:pt.x,cy:pt.y,r:narrow?4.7:5.7,fill:pt.color,stroke:'white','stroke-width':1.2,'data-pair':p.original});
    }
    marker = add('circle',{r:narrow?7:9,fill:'none',stroke:ink,'stroke-width':2,'pointer-events':'none'});
    stage.replaceChildren(svg,tip);
    render();
  }

  function render() {
    const p = hovered || selected;
    details.textContent = selected?'→ '+selected.sequel+'   ·   '+values(selected):'Select an original to see its sequel and both differences.';
    marker.setAttribute('visibility',p?'visible':'hidden');
    tip.hidden = !p;
    if (!p) return;
    const {x,y} = positions.get(p);
    marker.setAttribute('cx',x);
    marker.setAttribute('cy',y);
    tip.replaceChildren(create('strong','',p.original),span('','→ '+p.sequel),span('',values(p)));
    const scale = svg.clientWidth/svg.viewBox.baseVal.width;
    tip.style.left = Math.max(0,Math.min(svg.clientWidth-tip.offsetWidth,x*scale-tip.offsetWidth/2))+'px';
    tip.style.top = (y*scale>tip.offsetHeight+14?y*scale-tip.offsetHeight-12:y*scale+12)+'px';
  }
  function nearest(event) {
    const title = event.target.dataset.pair;
    if (title) return pairs.find(p=>p.original===title);
    const box = svg.getBoundingClientRect();
    const scale = box.width/svg.viewBox.baseVal.width;
    let best = event.pointerType==='touch'?22:12, found;
    for (const [p,pt] of positions) {
      const distance = Math.hypot(event.clientX-box.left-pt.x*scale,event.clientY-box.top-pt.y*scale);
      if (distance<best) { best=distance; found=p; }
    }
    return found;
  }
  function choose(pair) {
    selected = pair;
    hovered = null;
    select.value = pair?.original || '';
    render();
  }
  stage.onpointermove = e=>{
    if (e.pointerType==='touch') return;
    const p = nearest(e);
    if (hovered!==p) { hovered=p; render(); }
  };
  stage.onpointerleave = ()=>{ hovered=null; render(); };
  stage.onclick = e=>{
    const p = nearest(e);
    if (p || selected) choose(p===selected?null:p);
    else expand.click();
  };
  select.onchange = ()=>choose(pairs.find(p=>p.original===select.value));
  document.addEventListener('keydown',e=>{
    if (e.key==='Escape' && !document.querySelector('dialog[open]')) choose(null);
  });
  document.addEventListener('pointerdown',e=>{
    if (!chart.contains(e.target) && (selected || hovered)) choose(null);
  });
  image.removeAttribute('srcset');
  image.loading = 'eager';
  chart.append(title,subtitle,header,stage,axis,summary,note,controls,credit);
  chart.classList.add('relevance-plot','movie-sequels');
  draw();
  new ResizeObserver(()=>{
    if ((stage.clientWidth < 625) !== narrow) draw();
    else render();
  }).observe(stage);

  // This example always uses the adjusted estimates, independently of the scatterplot toggle.
  function drawCompanion() {
    const img = document.querySelector('.post-content img[src$="/movie-staying-power/original_sequel_curves.png"]');
    const link = img?.closest('a');
    const figure = link?.closest('p');
    const reference = document.getElementById('movie-bma');
    if (!figure || !reference) return;
    const {rate,k} = JSON.parse(reference.textContent).reference.median_rates;
    const [[,deltaRate],[,deltaK]] = data.adjusted.estimates;
    const films = [
      {name:'Original', color:'#225fc5', rate, k},
      {name:'First sequel', color:'#ce491c', rate:rate+deltaRate, k:k+deltaK}
    ];
    if (!films.every(f=>f.rate>0 && f.k>0)) return;

    const title = span('relevance-title','Sequels have longer hype and less staying power');
    const png = download.cloneNode(true);
    png.href = img.src;
    png.download = 'original_sequel_curves.png';
    png.title = 'Download sequel curves as PNG';
    png.setAttribute('aria-label',png.title);
    title.append(png);
    const subtitle = span('relevance-note','An example using the adjusted sequel estimates and an original with median decay rates.');
    const legend = span('sequel-key');
    for (const film of films) {
      const label = create('strong','',film.name);
      label.style.color = film.color;
      legend.append(label);
    }
    const panels = span('hype-panels');
    const percent = (share,digits=1) => (100*share).toFixed(digits)+'%';
    const ratio = week => percent((1+week)**-deltaK,0);
    const note = span('relevance-note','With equal starts, the sequel has '+ratio(13)+
      ' as much sustained attention after 13 weeks and '+ratio(52)+' after 52 weeks.');
    const reset = [];
    function panel(power) {
      const name = power?'Sustained attention remaining':'Hype remaining';
      const section = span('hype-panel');
      const stage = span('population-stage');
      section.append(create('strong','',name),stage);
      panels.append(section);
      const end = power?52:10, step = power?1:.1;
      const share = (film,t) => power?(1+t)**-film.k:Math.exp(-film.rate*t);
      const x = t => 43+300*t/end, y = v => 190-177*v;
      const add = (parent,tag,attrs={})=>{
        const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
        for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
        parent.append(el);
        return el;
      };
      const svg = add(stage,'svg',{viewBox:'0 0 360 245','aria-hidden':'true'});
      const line = (parent,x1,y1,x2,y2,stroke='#dfe8ef')=>add(parent,'line',{x1,y1,x2,y2,stroke});
      const dot = (parent,cx,cy,fill,r=4)=>add(parent,'circle',{cx,cy,r,fill,stroke:'white','stroke-width':1});
      const label = (parent,tx,ty,value,fill=muted,anchor='middle',bold=false,size=12.5)=>{
        add(parent,'text',{x:tx,y:ty,fill,'text-anchor':anchor,'dominant-baseline':'central',
          'font-weight':bold?700:400,'font-size':size}).textContent=value;
      };
      for (let t=0;t<=end;t+=power?13:2) {
        line(svg,x(t),13,x(t),194);
        label(svg,x(t),207,t);
      }
      for (const v of [0,.25,.5,.75,1]) {
        line(svg,39,y(v),343,y(v));
        label(svg,34,y(v),percent(v,0),muted,'end');
      }
      label(svg,193,231,'Weeks since peak →',ink,'middle',true,14);
      for (const f of films) {
        const points = Array.from({length:521},(_,i)=>{
          const t = end*i/520;
          return x(t)+','+y(share(f,t));
        });
        add(svg,'polyline',{points:points.join(' '),fill:'none',stroke:f.color,'stroke-width':3});
      }
      const defaults = add(svg,'g');
      const cursor = add(svg,'g');
      if (power) {
        add(defaults,'rect',{x:96,y:23,width:243,height:77,fill:'white'});
        line(defaults,102,48,334,48);
        films.forEach((f,i)=>{
          label(defaults,104,63+i*22,f.name,f.color,'start',true);
          for (const [week,pos] of [[13,232],[52,302]]) {
            if (!i) label(defaults,pos,36,'Week '+week,muted,'middle',true);
            const v = share(f,week);
            label(defaults,pos,63+i*22,percent(v),f.color,'middle',true,13.5);
            dot(defaults,x(week),y(v),f.color,3.6);
          }
        });
      } else {
        films.forEach((f,i)=>{
          const half = Math.LN2/f.rate;
          line(defaults,x(half),y(.5),x(half),y(0),f.color);
          dot(defaults,x(half),y(.5),f.color,4.7);
          label(defaults,x(half)+(i?10:-5),y(.5)+(i?-13:17),half.toFixed(1)+' wk',f.color,i?'start':'end',true,13);
        });
      }
      stage.tabIndex = 0;
      stage.setAttribute('role','slider');
      stage.setAttribute('aria-label',name+' by week since peak');
      stage.setAttribute('aria-valuemin','0');
      stage.setAttribute('aria-valuemax',end);
      let week = power?13:2;
      function show(active) {
        const heading = 'Week '+week;
        const values = films.map(f=>percent(share(f,week)));
        const comparison = power?'Sequel has '+ratio(week)+' as much':'';
        stage.setAttribute('aria-valuenow',week);
        stage.setAttribute('aria-valuetext',[heading,...films.map((f,i)=>f.name+' '+values[i]),comparison].filter(Boolean).join('. '));
        defaults.setAttribute('visibility',active?'hidden':'visible');
        cursor.replaceChildren();
        if (!active) return;
        line(cursor,x(week),13,x(week),190,muted).setAttribute('stroke-dasharray','3 3');
        for (const f of films) dot(cursor,x(week),y(share(f,week)),f.color);
        // Keep the readout in the open space above the curves.
        add(cursor,'rect',{x:177,y:18,width:164,height:power?94:72,fill:'white',stroke:'#cddce9',rx:4});
        label(cursor,187,32,heading,ink,'start',true,13);
        films.forEach((f,i)=>{
          label(cursor,187,54+i*21,f.name,f.color,'start',true);
          label(cursor,331,54+i*21,values[i],f.color,'end',true,13);
        });
        if (power) label(cursor,187,97,comparison,muted,'start',false,12);
      }
      function move(value) {
        week = Math.max(0,Math.min(end,Number((Math.round(value/step)*step).toFixed(1))));
        show(true);
      }
      function track(e) {
        const rect = svg.getBoundingClientRect();
        move(((e.clientX-rect.left)*360/rect.width-43)*end/300);
      }
      stage.onpointermove = e=>{ if (e.pointerType!=='touch' || e.buttons) track(e); };
      stage.onpointerleave = e=>{ if (e.pointerType!=='touch') show(false); };
      stage.onclick = track;
      stage.onfocus = ()=>{ if (stage.matches(':focus-visible')) show(true); };
      stage.onblur = ()=>show(false);
      stage.onkeydown = e=>{
        const jump = power?13:1;
        const keys = {ArrowLeft:week-step,ArrowDown:week-step,ArrowRight:week+step,ArrowUp:week+step,
          Home:0,End:end,PageUp:week+jump,PageDown:week-jump};
        if (!Object.hasOwn(keys,e.key)) return;
        e.preventDefault();
        move(keys[e.key]);
      };
      reset.push(()=>show(false));
      show(false);
    }
    panel(false);
    panel(true);
    document.addEventListener('keydown',e=>{ if (e.key==='Escape') reset.forEach(clear=>clear()); });
    document.addEventListener('pointerdown',e=>{ if (!panels.contains(e.target)) reset.forEach(clear=>clear()); });
    img.removeAttribute('srcset');
    img.loading = 'eager';
    link.setAttribute('aria-label','Open full-size original and sequel curves');
    figure.append(title,subtitle,legend,panels,note,credit.cloneNode(true));
    figure.classList.add('relevance-plot','movie-year-chart','sequel-curves');
  }
  drawCompanion();
})();
