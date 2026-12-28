const loadQuality=(()=>{
 let data,chart,timer,requestId=0,suite='development'
 const pct=x=>(x*100).toFixed(1)+'%'
 const date=t=>new Date(t*1000).toLocaleString()
 const metricValues=r=>[r.hits_at_1/r.questions,r.hits_at_4/r.questions,r.mrr_at_4,1-r.false_hits.length/r.negative_queries]
 const rank=n=>n==null?'Miss':'#'+n
 function draw(){
  const chosen=data.runs.find(r=>r.id===Number($('runSelect').value))
  const base=data.reference[suite], current=chosen?.[suite]||base
  const values=metricValues(current), baseline=metricValues(base)
  const results=chosen?current.results:base.results.map(r=>[r.rank,null])
  for(const b of $('suites').children)b.setAttribute('aria-pressed',suite===b.dataset.suite)
  for(const id of ['qualityMetrics','impact','checks','caseRows'])$(id).replaceChildren()
  const correct=chosen?chosen.decisions.filter((v,i)=>v===data.claims[i][2]).length:0
  $('evaluationStatus').textContent=data.running?'Running locally in a temporary index… You can keep chatting.':
   data.error||(!chosen?'Showing the recorded retrieval baseline. Run an evaluation to measure the current build.':
   (current.regressed?'Retrieval regression detected':'Retrieval baseline met')+' · '+current.questions+' positive and '+current.negative_queries+' negative queries · '+current.median_ms.toFixed(1)+' ms median')
  $('evaluationStatus').classList.toggle('warn',!!data.error||!!current.regressed)
  $('buildId').textContent=chosen?'Build '+chosen.build.slice(0,8):'Baseline'
  ;['Hit@1','Hit@4','MRR@4','Negative rejection'].forEach((label,i)=>{
   const card=add($('qualityMetrics'),'div',label,'panel metric')
   const format=x=>i===2?x.toFixed(4):pct(x)
   add(card,'strong',format(values[i]))
   const delta=values[i]-baseline[i]
   const caption=chosen?'Baseline '+format(baseline[i])+(delta>0?' ↑':delta<0?' ↓':' · tied'):'Recorded baseline'
   add(card,'small',caption,delta<0?'deltaBad':delta>0?'deltaGood':'')
  })
  const history=[base,...data.runs.slice().reverse().map(r=>r[suite])]
  const labels=['Baseline',...data.runs.slice().reverse().map(r=>'#'+r.id)]
  if(chart)chart.destroy()
  chart=new Chart($('qualityChart'),{type:'line',data:{labels,datasets:[0,1,3].map((i,j)=>({
   label:['Hit@1','Hit@4','Negative rejection'][j],data:history.map(row=>+(metricValues(row)[i]*100).toFixed(2)),
   borderColor:['#7055ed','#13a998','#e79b36'][j],pointRadius:3,borderWidth:2
  }))},options:{animation:false,maintainAspectRatio:false,plugins:{legend:{display:false}},
   scales:{y:{min:0,max:100,ticks:{callback:v=>v+'%'}},x:{ticks:{maxTicksLimit:6},grid:{display:false}}}}})
  if(chosen){
   const changes=results.map(([after,before])=>(before??6)-(after??6))
   for(const [label,count,color] of [['Improved',changes.filter(n=>n>0).length,'#13a998'],['Unchanged',changes.filter(n=>!n).length,'#7055ed'],['Worse',changes.filter(n=>n<0).length,'#de526f']]){
    const line=add($('impact'),'div','','detail')
    add(line,'span',label);add(line,'b',count+' / '+results.length)
    const bar=add(add($('impact'),'div','','track'),'div','')
    bar.style.width=100*count/results.length+'%';bar.style.background=color
   }
  }else add($('impact'),'p','Run an evaluation to compare rankings.','caption')
  const filter=$('caseFilter').value
  function row(question,old,before,after,result,bad){
   const tr=add($('caseRows'),'tr','')
   for(const cell of [question,old,before,after])add(tr,'td',cell)
   add(add(tr,'td',''),'span',result,'code'+(bad?' bad':''))
  }
  results.forEach(([after,before],i)=>{
   const old=base.results[i], worse=(after??6)>(old.rank??6),miss=!after||after>4
   if(filter==='negative'||(filter==='review'&&!miss&&!worse)||(filter==='changed'&&(!chosen||before===after)))return
   row(old.question,rank(old.rank),chosen?rank(before):'—',rank(after),miss?'Miss@4':worse?'Lower rank':'Hit@4',miss||worse)
  })
  data.negatives[suite].forEach((q,i)=>{
   const bad=chosen?current.false_hits.includes(i):base.false_hits.includes(q)
   if(filter==='changed'||(filter==='review'&&!bad))return
   row(q,base.false_hits.includes(q)?'Match':'None','—',bad?'Match':'None',bad?'False hit':'Rejected',bad)
  })
  if(!$('caseRows').children.length)add(add($('caseRows'),'tr',''),'td','No cases for this filter.').colSpan=5
  $('verificationScore').textContent=chosen?correct+' / '+data.claims.length+' correct':'Awaiting evaluation'
  if(chosen)data.claims.forEach(([passage,claim,expected],i)=>{
   const actual=chosen.decisions[i],item=add($('checks'),'details',''),title=add(item,'summary','')
   add(title,'span',actual===expected?'Pass':'Fail',actual===expected?'code':'code bad')
   title.append(document.createTextNode(claim))
   add(item,'p','Evidence · '+passage)
   add(item,'p','Expected '+(expected?'accept':'reject')+' · Actual '+(actual?'accept':'reject'))
  })
 }
 async function load(start=false){
  const id=++requestId
  clearTimeout(timer)
  $('evaluate').disabled=true
  try{
   if(start){
    const res=await fetch('/api/quality',{method:'POST',headers:{'X-KnowledgeForge':'evaluate'}})
    if(!res.ok&&res.status!==409)throw Error()
   }
   const res=await fetch('/api/quality',{cache:'no-store'})
   if(!res.ok)throw Error()
   const next=await res.json()
   if(id!==requestId)return
   const changed=next.runs[0]?.id!==data?.runs[0]?.id
   data=next
   if(changed||!$('runSelect').children.length){
    $('runSelect').replaceChildren()
    for(const r of data.runs)add($('runSelect'),'option','#'+r.id+' · '+date(r.ts)).value=r.id
    if(!data.runs.length)add($('runSelect'),'option','Baseline only').value=''
   }
   draw()
   $('evaluate').disabled=data.running
   $('evaluate').textContent=data.running?'Evaluating…':'▶ Run evaluation'
   if(data.running)timer=setTimeout(()=>{if(location.hash==='#quality')load()},2000)
  }catch{
   if(id===requestId){
    $('evaluationStatus').textContent='Could not load quality results. Return to Quality to retry.'
    $('evaluate').disabled=false
   }
  }
 }
 $('evaluate').onclick=()=>load(true)
 for(const b of $('suites').children)b.onclick=()=>{suite=b.dataset.suite;if(data)draw()}
 $('runSelect').onchange=$('caseFilter').onchange=()=>{if(data)draw()}
 return load
})()
