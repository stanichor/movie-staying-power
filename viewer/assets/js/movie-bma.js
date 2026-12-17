(() => {
  'use strict';
  const source = document.getElementById('movie-bma');
  if (!source || !window.ResizeObserver) return;
  const data = JSON.parse(source.textContent);
  const weeks = data.reference.weeks;
  const ink = '#102e48', slate = '#506981', blue = '#2462bc', grid = '#dfe8ef';
  const percent = p => p > .9999 ? '>99.99%' : (100*p).toFixed(1)+'%';
  const weight = p => p < .0001 ? '<0.01%' : (100*p).toFixed(2)+'%';
  const signed = v => (v>0?'+':'')+v.toFixed(3).replace('-','−');
  const tick = v => v ? v.toFixed(2).replace('-','−') : '0';
  const terms = Object.keys(data.overview).sort((a,b)=>data.overview[b].p-data.overview[a].p);
  const element = (tag, cls, text='') => {
    const el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    return el;
  };
  const span = (cls, text) => element('span', cls, text);
  function add(parent, tag, attrs={}) {
    const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    parent.append(el);
    return el;
  }
  const label = (parent,x,y,text,size=14,color=ink,bold=false,anchor='start') => {
    const el = add(parent,'text',{x,y,'dominant-baseline':'central','text-anchor':anchor,
      fill:color,'font-size':size,'font-weight':bold?700:400});
    el.textContent = text;
  };
  const line = (parent,x1,y1,x2,y2,stroke=grid,w=1) => add(parent,'line',{x1,y1,x2,y2,stroke,'stroke-width':w});
  const rect = (parent,x,y,width,height,fill) => add(parent,'rect',{x,y,width,height,fill});

  function enhance(name, paired) {
    const img = document.querySelector('.post-content img[src$="/'+name+'.png"]');
    const expand = img?.closest('a');
    const chart = expand?.closest('p');
    if (!chart) return;
    const url = img.src;
    const title = span('relevance-title',paired ? 'What predicts how quickly attention fades?' :
      'Release year and peak both predict long-term decay');
    const download = element('a','relevance-download');
    download.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/></svg>';
    title.append(download);
    const header = span('bma-header');
    const note = span('relevance-note');
    const switcher = span('bma-units');
    switcher.setAttribute('role','group');
    switcher.setAttribute('aria-label','Chart units');
    const explanation=span('bma-explanation');
    const originalAlt=img.alt;
    let unit='standardized', small, pinned, active;
    const buttons = ['Standardized','Intuitive'].map(text=>{
      const button = element('button','',text);
      button.type = 'button';
      button.onclick = () => { unit=text.toLowerCase(); draw(); };
      switcher.append(button);
      return button;
    });
    header.append(note,switcher);
    const stage = span('bma-stage');
    const svg = add(stage,'svg',{role:'group','aria-label':title.textContent});
    const tip = span('population-tip');
    tip.hidden=true;
    tip.setAttribute('aria-hidden','true');
    stage.append(tip);
    const foot = span('figure-credit');
    const sources = paired?'Google Trends · IMDb · The Numbers · BLS CPI':'Google Trends';
    foot.append(span('',sources+' · 206 movies, 2004–2024'),element('strong','','stanichor.net · Dec 2026'));
    const rows = new Map();

    function show(id) {
      active=id;
      const current=rows.get(id);
      for (const [key,row] of rows) {
        row.g.classList.toggle('active',key===id);
        row.g.classList.toggle('linked',Boolean(current && current.model!==row.model &&
          (current.model ? current.names.includes(key) : row.names.includes(id))));
        row.g.setAttribute('aria-pressed',String(pinned===key));
      }
      tip.hidden=!current;
      if (!current) return;
      tip.replaceChildren(element('strong','',current.heading),...current.lines.map(t=>span('',t)));
      const box=current.g.getBoundingClientRect();
      const y=box.top-stage.getBoundingClientRect().top;
      tip.style.top=(y>=tip.offsetHeight+6 ? y-tip.offsetHeight-6 : y+box.height+6)+'px';
    }
    function row(id,y,height,heading,lines,names) {
      const g=add(svg,'g',{role:'button',tabindex:0,'data-row':id,
        'aria-label':[heading,...lines].join('. ')});
      rows.set(id,{g,heading,lines,names,model:Boolean(names)});
      rect(g,1,y-height/2,(small?340:744)-2,height,'transparent').setAttribute('class','bma-hit');
      g.onpointerenter=e=>{ if(e.pointerType!=='touch') show(id); };
      g.onpointerleave=e=>{ if(e.pointerType!=='touch') show(pinned); };
      g.onfocus=()=>{ if(g.matches(':focus-visible')) show(id); };
      g.onblur=()=>show(pinned);
      g.onclick=()=>{ pinned=pinned===id?null:id; show(pinned); };
      g.onkeydown=e=>{
        if (e.key==='Enter'||e.key===' ') {
          e.preventDefault();
          g.onclick();
        } else if (['ArrowUp','ArrowDown','Home','End'].includes(e.key)) {
          e.preventDefault();
          const keys=Array.from(rows.keys());
          const i=e.key==='Home'?0:e.key==='End'?keys.length-1:keys.indexOf(id)+(e.key==='ArrowUp'?-1:1);
          rows.get(keys[i])?.g.focus();
        }
      };
      return g;
    }
    function description(effect,metric) {
      const [lo,mean,hi]=effect[unit];
      if (unit==='standardized') return [metric+'  '+signed(mean)+'   ·   90% CrI ['+signed(lo)+', '+signed(hi)+']'];
      const base=metric==='k'?weeks.k:weeks.rate;
      const name=metric==='k'?'Time to 25%':'Hype half-life';
      return [
        name+'  '+base.toFixed(2)+' → '+(base*mean).toFixed(2)+' weeks',
        mean.toFixed(2)+'×  ·  90% CrI ['+lo.toFixed(2)+'×, '+hi.toFixed(2)+'×]'
      ];
    }
    function interval(parent,effect,y,X) {
      const [lo,mean,hi]=effect[unit];
      const faster=unit==='intuitive'?mean<1:mean>=0;
      const color=faster?'#007e72':'#c9491a';
      const g=add(parent,'g',{'data-effect':'',opacity:effect.p<.5 ? .53 : 1});
      const range=line(g,X(lo),y,X(hi),y,color,5);
      range.setAttribute('stroke-linecap','round');
      range.setAttribute('opacity',.56);
      add(g,'circle',{cx:X(mean),cy:y,r:5.7,fill:color,stroke:'white','stroke-width':1.4});
      return g;
    }
    function overview() {
      const times=unit==='intuitive';
      const start=small?29:37, step=small?64:46, base=start+step*3;
      const X=v=>(small?18:162)+(times?(v-.78)/.34:(v+.025)/.09)*(small?158:283);
      const left=small?204:488, w=small?75:173, end=small?339:743;
      const heading=times?(small?'Time to 25% remaining':'Time until 25% of sustained attention remains'):
        (small?'Change in k':'Decay of sustained attention (k)');
      label(svg,1,12,heading,15.5,ink,true);
      label(svg,left,12,small?'Inclusion':'Inclusion probability',15.5,ink,true);
      for (const t of times?[.8,.9,1,1.1]:[-.02,0,.02,.04,.06]) {
        const neutral=t===(times?1:0);
        const guide=(y1,y2)=>line(svg,X(t),y1,X(t),y2,neutral?'#9bb0c2':grid,neutral?1.4:1);
        if (small) terms.forEach((_,i)=>guide(start+i*step+27,start+i*step+57));
        else guide(start,base);
        label(svg,X(t),base+16,times?t+'×':tick(t),12,slate,false,'middle');
      }
      for (const t of [0,.5,1]) {
        line(svg,left+w*t,start,left+w*t,base);
        if (!small||t!==.5) label(svg,left+w*t,base+16,t*100+'%',12,slate,false,'middle');
      }
      terms.forEach((key,i)=>{
        const effect=data.overview[key], p=effect.p;
        const mid=start+step*(i+.5), y=mid+(small?10:0);
        const g=row(key,mid,step,data[unit][key],[...description(effect,'k'),percent(p)+' inclusion probability']);
        const body=interval(g,effect,y,X);
        label(body,1,small?mid-16:y,data[unit][key],14,ink,true);
        rect(body,left,y-9,w*p,18,blue).setAttribute('opacity',.75);
        label(body,end,y,percent(p),13.5,ink,true,'end');
      });

      const top=base+72, rowHeight=small?36:31;
      line(svg,0,base+45,end,base+45);
      label(svg,1,top,small?'Predictors in model':'Which predictors are in each model?',small?14:16,ink,true);
      const x0=small?174:355, len=small?98:315;
      label(svg,x0,top,small?'Model probability':'Posterior model probability',small?14:16,ink,true);
      const cols=small?[20,76,132]:[49,161,272];
      const predictors=times?{year:'Release year',log2_peak:'Peak',lambda:'Hype decay'}:data.standardized;
      terms.forEach((key,j)=>label(svg,cols[j],top+31,small?['Year','Peak',times?'Hype':'λ'][j]:predictors[key],12.5,slate,true,'middle'));
      for (const t of small?[0,.5,1]:[0,.25,.5,.75,1]) {
        const x=x0+len*t;
        label(svg,x,top+31,t*100+'%',12,slate,false,'middle');
        line(svg,x,top+48,x,top+48+data.models.length*rowHeight);
      }
      data.models.forEach(({p,terms:names},i)=>{
        const y=top+48+(i+.5)*rowHeight;
        const model=names.map(key=>predictors[key]).join(' + ') || 'Intercept only';
        const g=row('model-'+i,y,rowHeight,model,[weight(p)+' posterior model probability'],names);
        if (i===0) g.classList.add('leading');
        terms.forEach((key,j)=>{
          if (names.includes(key)) add(g,'circle',{cx:cols[j],cy:y,r:5,fill:i?slate:blue});
          else line(g,cols[j]-4,y,cols[j]+4,y,'#adbfce',1.4);
        });
        rect(g,x0,y-7,len*p,14,i?'#a3bdd7':blue);
        label(g,end,y,weight(p),13,i?slate:blue,!i,'end');
      });
      return top+48+data.models.length*rowHeight+4;
    }
    function comparison() {
      const times=unit==='intuitive';
      const step=small?76:54, top=small?65:76, bottom=top+step*data.order.length;
      const end=small?340:744, divider=small?170:435;
      const axes=[{title:'Sustained attention',metric:'k',cap:.082,tick:.04},
        {title:'Hype',metric:'λ per week',cap:.136,tick:.06}];
      if (!small) label(svg,1,54,unit==='standardized'?'Predictor':'Comparison',14,slate,true);
      line(svg,divider,0,divider,small?top:bottom,'#cbd9e5');
      axes.forEach((axis,i)=>{
        const center=small?85+170*i:223+318*i;
        const X=v=>center+(times?(v-1.1)/.33:v/axis.cap)*(small?66:98);
        axis.X=X;
        axis.center=center;
        label(svg,small?center:center+44,17,axis.title,small?14.5:17,ink,true,'middle');
        const metric=times?(i?'Half-life':'Time to 25% remaining'):'Change in '+axis.metric;
        label(svg,center,small?44:54,metric,13.2,slate,true,'middle');
        if (!small) label(svg,center+193,54,'Inclusion',13.2,slate,true,'end');
        const ticks=times?[.8,1,1.2,1.4]:(small?[-2,0,2]:[-2,-1,0,1,2]).map(j=>j*axis.tick);
        for (const t of ticks) {
          const neutral=t===(times?1:0);
          const guide=(y1,y2)=>line(svg,X(t),y1,X(t),y2,neutral?'#97aec1':grid,neutral?1.5:1);
          if (small) {
            data.order.forEach((name,j)=>{
              if (i && !data.rate[name]) return;
              const y=top+(j+.5)*step;
              guide(y-11,y+11);
            });
          } else guide(top,bottom-(i?step:0));
          label(svg,X(t),bottom+16,times?t+'×':tick(t),11.8,slate,false,'middle');
        }
      });
      data.order.forEach((key,i)=>{
        const mid=top+step*(i+.5);
        const k=data.k[key], rate=data.rate[key];
        const lines=description(k,'k');
        if (rate) lines.push(...description(rate,'λ'));
        else if (!times) lines.push('Hype decay is only used to predict k.');
        line(svg,0,mid-step/2,end,mid-step/2);
        const g=row(key,mid,step,data[unit][key],lines);
        const support='Sustained attention inclusion '+percent(k.p)+(rate?', hype inclusion '+percent(rate.p):'');
        g.setAttribute('aria-label',g.getAttribute('aria-label')+'. '+support);
        if (small) line(g,divider,mid-11,divider,mid+31,'#cbd9e5');
        label(g,small?170:1,small?mid-24:mid,data[unit][key],14,key==='lambda'?'#7c91a3':ink,true,small?'middle':'start');
        [k,rate].forEach((effect,j)=>{
          const center=axes[j].center;
          if (!effect) {
            label(g,small?center:center+42,mid+5,'—',14,slate,false,'middle');
            return;
          }
          const body=interval(g,effect,mid,axes[j].X);
          label(body,small?center:center+193,small?mid+23:mid,percent(effect.p)+(small?' inclusion':''),
            small?12.5:13.7,ink,true,small?'middle':'end');
        });
      });
      return bottom+30;
    }
    function draw() {
      small=stage.clientWidth<610;
      const standard=unit==='standardized';
      buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number(!standard))));
      const reference=paired?
        'At the median decay rates, 1× is '+weeks.k.toFixed(2)+' weeks for sustained attention and '+weeks.rate.toFixed(2)+' weeks for hype.':
        'At the median decay rate, 1× is '+weeks.k.toFixed(2)+' weeks.';
      note.textContent=standard?'Change per predictor SD, conditional on inclusion. Lines show 90% credible intervals.':
        (paired?'Longer times mean slower decay.':reference)+' Lines show 90% credible intervals given inclusion.';
      explanation.textContent=standard?'A positive coefficient means faster decay. Rows are ordered by the higher inclusion probability.':reference;
      img.alt=standard?originalAlt:originalAlt+' '+reference+' Values above 1× mean longer durations.';
      const src=standard?url:url.replace(/\.png$/,'_intuitive.png');
      if (img.src!==src) img.src=src;
      expand.href=download.href=src;
      download.download=src.split('/').pop();
      download.title='Download '+unit+' chart as PNG';
      download.setAttribute('aria-label',download.title);
      expand.setAttribute('aria-label','Open full-size '+unit+' chart');
      rows.clear();
      svg.replaceChildren();
      const height=paired?comparison():overview();
      svg.setAttribute('viewBox','0 0 '+(small?340:744)+' '+height);
      show(pinned);
    }
    function clear() { pinned=null; show(null); }
    document.addEventListener('keydown',e=>{ if(e.key==='Escape' && (active||pinned)) clear(); });
    document.addEventListener('pointerdown',e=>{ if(!chart.contains(e.target) && (active||pinned)) clear(); });
    svg.onclick=e=>{
      if (e.target.closest('[data-row]')) return;
      if (pinned) clear();
      else expand.click();
    };
    img.removeAttribute('srcset');
    img.loading='eager';
    chart.append(title,header,stage);
    if (paired) chart.append(explanation);
    chart.append(foot);
    chart.classList.add('relevance-plot','movie-bma',paired?'bma-paired':'bma-overview');
    draw();
    new ResizeObserver(()=>{
      if ((stage.clientWidth<610)!==small) draw();
      else if (active) show(active);
    }).observe(stage);
  }
  enhance('k_bma_overview',false);
  enhance('k_and_lambda_bma',true);
})();
