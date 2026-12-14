(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const {report, fields, data, timing, forward} = JSON.parse($('archive').textContent);
  const n = (x, digits=0) => x == null ? '—' : x.toLocaleString('en-US',
    {minimumFractionDigits:digits, maximumFractionDigits:digits});
  const pct = (x, digits=1) => x == null ? '—' : n(100*x, digits)+'%';
  const stamp = x => new Date(x*1000).toISOString().replace('T',' ').slice(0,16);
  const inputTime = r => stamp(r.origin).replace(' ','T');
  const ratio = (a,b) => n(a)+' of '+n(b);
  const title = {pump:'Pump', dump:'Dump', either:'Either side', direction:'Direction'};
  function el(tag, text='', cls=''){
    const node=document.createElement(tag);
    if (text!=='') node.textContent=text;
    if (cls) node.className=cls;
    return node;
  }
  function figure(label, value, context){
    const box=el('div');
    box.append(el('span',label), el('strong',value), el('small',context));
    return box;
  }
  const ci = interval => interval ? '95% interval '+interval.map(p=>pct(p)).join(' to ') : 'Interval unavailable';
  function liveCheck(){
    const market=$('live-market').value, h=$('live-window').value;
    const s=forward.assets[market][h];
    const digits=market==='btc'?2:4, unit=market==='btc'?'USDT':'points per 100';
    const correct=s.outcomes.reduce((total,row)=>total+row.direction_credit,0);
    const inside=s.outcomes.filter(row=>row.covered_80).length;
    $('live-summary').replaceChildren(
      figure('Correct direction',n(correct,Number.isInteger(correct)?0:1)+' of '+n(s.n),s.n?pct(s.accuracy,2)+' · small sample':'Pending'),
      figure('Median forecast MAE',n(s.mae,digits),unit),
      figure('No-change MAE',n(s.no_change_mae,digits),unit),
      figure('Inside 80% range',ratio(inside,s.n),s.n?pct(s.coverage_80,2)+' of scored closes':'Pending'));
    $('live-counts').textContent=n(s.n)+' scored · '+n(s.pending)+' pending · '+n(s.missing)+' missing outcomes · '+
      n(s.missed_issues)+' missing issues due by the cutoff. '+n(s.signal.hits)+' correct from '+n(s.signal.calls)+' direction calls.';
    $('live-events').textContent=['pump','dump','either'].map(side=>
      title[side]+' · '+n(s[side].hits)+' hits, '+n(s[side].alerts)+' warnings, '+n(s[side].events)+' events').join('. ')+'.';
    const outcomes=new Map(s.outcomes.map(row=>[row.origin,row]));
    const rows=forward.issues.map(issue=>{
      const w=issue[market].windows[h], y=outcomes.get(issue.origin);
      const tr=el('tr'), cell=el('th',issue.origin.slice(5,10)+' '+issue.origin.slice(11,16));
      cell.scope='row';
      const seconds=(Date.parse(issue.issued_at)-Date.parse(issue.origin))/1000;
      const state=s.missing_origins.includes(issue.origin)?'Missing':'Pending';
      const direction=!y?'—':y.direction_credit===.5?'Tie':y.direction_credit?'Yes':'No';
      const flags=['pump','dump','either'].filter(k=>w['warn_'+k]).map(k=>title[k]).join(', ')||'None';
      const levels=!y?'—':y.pump&&y.dump?'Both':y.pump?'Pump':y.dump?'Dump':'Neither';
      const values=[n(seconds,1)+'s',n(issue[market].price,digits),n(w.median,digits),
        y?n(y.actual,digits):state,pct(w.prob_up,2),direction,
        n(w.lo_80,digits)+'–'+n(w.hi_80,digits),flags,levels];
      tr.append(cell,...values.map(value=>el('td',value)));
      return tr;
    });
    $('live-rows').replaceChildren(...rows);
  }
  if(forward){
    for(const id of ['live-market','live-window'])$(id).addEventListener('change',liveCheck);
    if(location.hash==='#forward')$('forward').open=true;
    liveCheck();
  }
  let asset, hours, event, direction, score, series, sample, digits, unit;
  const probability = r => direction ? Math.max(r.prob_up,1-r.prob_up) : r['prob_'+event];
  const outcome = r => direction ? (r.prob_up===.5 ? .5 : Number((r.prob_up>.5)===(r.actual>r.price)))
      : Number(event==='either' ? (r.pump || r.dump) : r[event]);
  const flagged = r => direction ? hours<=4 && probability(r)>=report.call_cutoff :
    probability(r)>=(event==='either' ? report.either_cutoff : report.warning_cutoff);
  const group = r => Number(r.prob_pump>=report.warning_cutoff)+2*Number(r.prob_dump>=report.warning_cutoff);
  const groupNames=['Neither','Pump only','Dump only','Both'];
  function timingGroups(){
    $('quiet').hidden=hours>24;
    if(hours<=24){
      // Count only preceding full windows. An incomplete lookback is unknown.
      const width=24/hours;
      for(const [i,r] of series.entries()){
        if(i<width || r.origin-series[i-width].origin!==86400)continue;
        r.quiet=series.slice(i-width,i).every(p=>!p.pump&&!p.dump);
      }
      const quiet=series.filter(r=>r.quiet);
      const hits=quiet.filter(r=>flagged(r)&&outcome(r)===1).length;
      const events=quiet.reduce((v,r)=>v+outcome(r),0);
      const alerts=quiet.filter(flagged).length;
      const intro='In '+n(quiet.length)+' windows, no individual '+hours+'h window in the preceding day had reached ±'+pct(score.threshold,0)+'. ';
      $('quiet').textContent=intro+(!quiet.length?'':direction?
        'Closing direction accuracy in those windows was '+pct(events/quiet.length,2)+'.':
        'Tide issued '+n(alerts)+' '+title[event].toLowerCase()+' warnings in those windows and caught '+ratio(hits,events)+' moves.');
    }
    const entries=new Map();
    for(const row of series){
      const key=stamp(row.origin).slice(0,7);
      if(!entries.has(key))entries.set(key,[]);
      entries.get(key).push(row);
    }
    const header=el('tr');
    const headings=direction?['UTC month','Tests','Direction','Calls','Call hits','MAE','Flat MAE']:
      ['UTC month','Tests','Events','Alerts','Hits','Precision','Recall'];
    for(const label of headings){
      const cell=el('th',label);
      cell.scope='col';header.append(cell);
    }
    $('month-head').replaceChildren(header);
    $('months').replaceChildren(...Array.from(entries,([key,rows])=>{
      const tr=el('tr'), cell=el('th',key);
      cell.scope='row';tr.append(cell);
      const count=rows.length, alerts=rows.filter(flagged), hits=alerts.filter(r=>outcome(r)===1).length;
      const events=rows.reduce((v,r)=>v+outcome(r),0);
      const meanError=field=>n(rows.reduce((v,r)=>v+Math.abs(r.actual-r[field]),0)/count,digits);
      const values=direction?[n(count),pct(events/count,2),n(alerts.length),n(hits),meanError('median'),meanError('price')]:
        [n(count),n(events),n(alerts.length),n(hits),alerts.length?pct(hits/alerts.length):'—',events?pct(hits/events):'—'];
      tr.append(...values.map(v=>el('td',v)));
      return tr;
    }));
  }
  function overlap(){
    const totals=Array.from({length:4},()=>[0,0,0,0]);
    let warnings=0, simultaneous=0, one=0, right=0;
    for(const row of series){
      const y=Number(row.pump)+2*Number(row.dump), x=group(row);
      totals[x][y]+=1;
      if(row.prob_either>=report.either_cutoff){
        warnings++;
        if(x===3)simultaneous++;
      }
      if(y===1||y===2){
        one++;
        right+=row.prob_pump===row.prob_dump ? .5 : Number((row.prob_pump>row.prob_dump)===(y===1));
      }
    }
    $('overlap').textContent=(!warnings?'There were no warnings at the 50% threshold for either side.':
      'In '+ratio(simultaneous,warnings)+' warnings at the 50% threshold for either side, the model also warned about both sides separately.')+
      ' A warning about volatility does not tell you which level will be reached.';
    $('groups').replaceChildren(...totals.map((values,i)=>{
      const tr=el('tr'), name=el('th',groupNames[i]);
      name.scope='row';
      tr.append(name,el('td',n(values.reduce((a,b)=>a+b,0))),...values.map(v=>el('td',n(v))));
      return tr;
    }));
    $('single').textContent=one?
      'Among the '+n(one)+' windows where only one level was reached, the higher-risk side was right '+
      n(right,Number.isInteger(right)?0:1)+' times ('+pct(right/one,2)+'). This group can only be identified afterwards. Equal probabilities earn half credit.':
      'No window reached just one of the two levels.';
    const lead=asset==='btc'&&!direction&&timing?.[hours]?.[event];
    $('timing').hidden=!lead?.alerts;
    if(lead?.alerts){
      const early=lead.hits_in_first_minutes;
      $('timing').textContent='One-minute data show '+n(early[1])+' hits in the first minute, '+n(early[5])+
        ' in the first five minutes and '+n(early[15])+' in the first fifteen minutes. Counting only first touches after five full minutes leaves '+
        ratio(lead.hits_with_5m_lead,lead.alerts)+' warnings correct ('+pct(lead.hits_with_5m_lead/lead.alerts,2)+
        '). Time starts at the scheduled close. Delivery delays are unknown.';
    }
  }
  function reliability(){
    const edges=direction ? [.5,.55,.6,.65,.7,1] : [0,.05,.1,.2,.3,.5,1];
    const host=$('bins');
    host.replaceChildren();
    for (let i=1;i<edges.length;i++){
      const lower=edges[i-1], upper=edges[i];
      const rows=series.filter(r=>probability(r)>=lower && (probability(r)<upper || upper===1));
      const label=pct(lower,0)+'–'+pct(upper,0);
      const bar=el('div','','bin');
      bar.append(el('span',label));
      if (!rows.length){
        bar.classList.add('empty');
        bar.append(el('small','No forecasts in this bin'));
      } else {
        const hits=rows.reduce((a,r)=>a+outcome(r),0);
        const seen=hits/rows.length;
        const predicted=rows.reduce((a,r)=>a+probability(r),0)/rows.length;
        const tracks=el('div'), amounts=el('div','','rates');
        for(const value of [predicted,seen]){
          const track=el('div','','track'), ink=el('i');
          ink.style.width=100*value+'%';
          track.append(ink);
          tracks.append(track);
          amounts.append(el('span',pct(value)));
        }
        const text=label+' bin. Predicted '+pct(predicted,2)+', observed '+pct(seen,2)+
          ' across '+n(rows.length)+' forecasts.';
        bar.setAttribute('role','img');
        bar.setAttribute('aria-label',text);
        bar.title=text;
        bar.append(tracks,amounts,el('div',n(rows.length)+(rows.length===1?' test':' tests'),'count'));
      }
      host.append(bar);
    }
    $('definition').textContent=direction ? 'Confidence in the more likely closing direction, compared with how often it was correct.' :
      'Each row groups forecasts with similar odds. The second bar shows how often the selected move happened.';
  }
  function summary(){
    const risk=score[event], price=score.price, d=score.direction, s=score.signal;
    const caption=asset==='btc'?'Bitcoin':'Basket';
    const duration=hours<168 ? hours+'h' : hours/24+'d';
    const move=(event==='pump'?'+':event==='dump'?'−':'±')+pct(score.threshold,0);
    $('subject').textContent=caption+' · '+duration+' · '+title[event]+(direction?'':' '+move);
    $('sample').textContent=n(score.n)+' tests · '+n(score.skipped)+' skipped';
    const summary=$('summary');
    if(direction){
      summary.replaceChildren(
        figure('Correct side',pct(d.accuracy,2),ci(d.ci95.accuracy)),
        figure('Always higher',pct(d.always_up,2),n(d.up)+' higher closes'),
        figure('Call hit rate',pct(s.precision,2),s.calls ? ratio(s.hits,s.calls)+' calls' : 'No calls'),
        figure('Share called',pct(s.coverage,2),n(score.n-s.calls)+' abstentions'));
      $('reading').textContent='Every forecast counts toward direction accuracy. Calls require at least 60% on one side at 1h or 4h. A flat close counts with the lower side. The Brier score was '+n(d.brier,5)+' versus 0.25000 for even odds. Lower scores are better.';
    } else {
      const limit=event==='either'?report.either_cutoff:report.warning_cutoff;
      summary.replaceChildren(
        figure('Warnings correct',pct(risk.precision,2),ratio(risk.hits,risk.alerts)+' warnings'),
        figure('Moves caught',pct(risk.recall,2),ratio(risk.hits,risk.events)+' events'),
        figure('Event frequency',pct(risk.rate,2),ratio(risk.events,score.n)+' windows'),
        figure('False warnings',n(risk.false_alarms),pct(risk.false_share)+' of warnings'));
      $('reading').textContent='The trigger was '+pct(limit,0)+'. '+n(risk.misses)+' qualifying moves had no warning. '+
        (risk.ci95.precision ? ci(risk.ci95.precision)+' for the warning hit rate. ' : 'Too little evidence for a stable interval on warning precision. ')+
        (asset==='btc'?'Bitcoin uses hourly highs and lows.':'The basket uses synchronized hourly closes only.');
    }
    if(score.n<100) $('reading').textContent+=' Very small sample. Interpret cautiously.';
    $('errors').replaceChildren(
      figure('Direction correct',pct(d.accuracy,2),n(score.n)+' windows'),
      figure('Median forecast MAE',n(price.mae,digits),unit),
      figure('No-change MAE',n(price.no_change_mae,digits),unit),
      figure('Inside 80% range',pct(price.coverage_80,2),'At the deadline'));
    const diff=price.no_change_mae-price.mae;
    $('baseline').textContent='The median forecast '+(diff>0?'reduced':diff<0?'increased':'did not change')+
      ' mean absolute error'+(diff?' by '+n(Math.abs(diff),digits+1)+' '+unit:'')+' compared with predicting no change. '+
      (price.ci95.mae_skill ? 'The 95% interval for relative error reduction runs from '+price.ci95.mae_skill.map(p=>pct(p,2)).join(' to ')+'.' :
        'There are too few independent blocks for a reliable interval.');
  }
  const filters={
    all:['All forecasts',()=>true],
    alerted:['Warnings issued',r=>flagged(r)],
    hit:['Correct warnings',r=>flagged(r)&&outcome(r)===1],
    false:['False warnings',r=>flagged(r)&&outcome(r)===0],
    missed:['Missed moves',r=>!flagged(r)&&outcome(r)===1],
    calls:['Direction calls',r=>flagged(r)],
    correct:['Correct direction',r=>outcome(r)===1],
    wrong:['Wrong direction',r=>outcome(r)===0],
    pumpOnly:['Only pump warned',r=>group(r)===1],
    dumpOnly:['Only dump warned',r=>group(r)===2],
    both:['Both sides warned',r=>group(r)===3],
    quiet:['After a quiet day',r=>r.quiet===true],
    recent:['After a move in the last day',r=>r.quiet===false],
    outside:['Closes outside the 80% range',r=>r.actual<r.lo_80 || r.actual>r.hi_80],
  };
  function example(index){
    const i=Math.max(1,Math.min(Math.trunc(index)||1,sample.length));
    $('position').value=sample.length?i:'';
    $('seek').value=i;
    $('prev').disabled=i===1;
    $('next').disabled=i>=sample.length;
    const host=$('example');
    if (!sample.length){
      host.replaceChildren(el('p','No windows match this selection.'));
      return;
    }
    const r=sample[i-1], hit=outcome(r), alarm=flagged(r);
    $('jump').value=inputTime(r);
    const result=direction ? ((alarm?'Call · ':'')+(hit===1?'Correct':hit===0?'Incorrect':'Tied odds')) :
      alarm ? (hit?'Warning hit':'False warning') : (hit?'Missed event':'No warning or event');
    const head=el('div','','row');
    head.append(el('h3',stamp(r.origin)+' UTC'),el('strong',result,'verdict'));
    const figures=el('div','','figures');
    const value=direction?(r.prob_up>.5?'Higher':r.prob_up<.5?'At or below':'Even'):title[event];
    const touched=r.pump&&r.dump?'Both':r.pump?'Pump':r.dump?'Dump':'Neither';
    figures.append(
      figure('Reference',n(r.price,digits),unit),
      figure('Median',n(r.median,digits),pct(r.median/r.price-1,2)+' projected'),
      figure('Actual close',n(r.actual,digits),pct(r.actual/r.price-1,2)+' realized'),
      figure(value+' odds',pct(probability(r),2),'Touched · '+touched));
    const pair=el('div','','pair');
    pair.append(el('b','80% range · '+n(r.lo_80,digits)+' to '+n(r.hi_80,digits)),
      el('span','Due '+stamp(r.origin+hours*3600)+' UTC'));
    host.replaceChildren(head,figures,pair,el('p','95% range · '+n(r.lo_95,digits)+' to '+n(r.hi_95,digits)),
      el('p','Side warnings · '+groupNames[group(r)]+' · Either warning · '+(r.prob_either>=report.either_cutoff?'Yes':'No')),
      el('p','P(higher) '+pct(r.prob_up,2)+' · Pump '+pct(r.prob_pump,2)+
      ' · Dump '+pct(r.prob_dump,2)+' · Either '+pct(r.prob_either,2)+'.'));
  }
  function pick(){
    sample=series.filter(filters[$('filter').value][1]);
    $('total').textContent='of '+n(sample.length);
    for(const id of ['seek','position']){
      $(id).max=Math.max(1,sample.length);
      $(id).disabled=sample.length<=1;
    }
    $('save').disabled=!sample.length;
    $('jump').disabled=sample.length<=1;
    $('jump').value='';
    $('jump').min=sample.length?inputTime(sample[0]):'';
    $('jump').max=sample.length?inputTime(sample[sample.length-1]):'';
    example(1);
  }
  function render(){
    asset=$('market').value;
    hours=Number($('window').value);
    event=$('event').value;
    direction=event==='direction';
    score=report.assets[asset][hours];
    digits=asset==='btc'?2:4;
    unit=asset==='btc'?'USDT':'points per 100';
    series=data[asset][hours].map(values=>Object.fromEntries(fields.map((f,i)=>[f,values[i]])));
    summary();
    overlap();
    timingGroups();
    reliability();
    const previous=$('filter').value;
    const keys=direction?['all','calls','correct','wrong','outside']:['all','alerted','hit','false','missed','outside'];
    keys.push('pumpOnly','dumpOnly','both');
    if(hours<=24)keys.push('quiet','recent');
    $('filter').replaceChildren(...keys.map(k=>new Option(filters[k][0],k)));
    $('filter').value=keys.includes(previous)?previous:'all';
    pick();
  }
  for(const id of ['market','window','event'])$(id).addEventListener('change',render);
  $('filter').addEventListener('change',pick);
  $('position').addEventListener('change',e=>example(e.target.value));
  $('jump').addEventListener('change',e=>{
    const stamp=Date.parse(e.target.value+'Z')/1000;
    if(!Number.isFinite(stamp))return;
    const index=sample.findIndex(row=>row.origin>=stamp);
    example(index===-1?sample.length:index+1);
  });
  $('seek').addEventListener('input',e=>example(e.target.value));
  $('prev').addEventListener('click',()=>example(Number($('position').value)-1));
  $('next').addEventListener('click',()=>example(Number($('position').value)+1));
  $('save').addEventListener('click',()=>{
    const labels=['market','hours','origin_utc','deadline_utc','threshold',...fields.slice(1),'event',
      direction?'called':'warned',direction?'direction_credit':'occurred'];
    const lines=sample.map(r=>[asset,hours,new Date(r.origin*1000).toISOString(),new Date((r.origin+hours*3600)*1000).toISOString(),
      score.threshold,...fields.slice(1).map(f=>r[f]),event,flagged(r),outcome(r)].join(','));
    const url=URL.createObjectURL(new Blob([[labels.join(','),...lines].join('\n')+'\n'],{type:'text/csv;charset=utf-8'}));
    const a=el('a');
    a.href=url;
    a.download=['tide',asset,hours+'h',event,$('filter').value].join('-')+'.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  render();
})();
