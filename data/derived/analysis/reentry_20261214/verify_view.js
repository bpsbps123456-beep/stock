// Run the offline viewer's pure functions on each rule, stock and window against CSV-derived totals.
"use strict";
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, 'compare.html'), 'utf8');
const code = html.split('<script>')[1].split('</script>')[0];
new vm.Script(code);
const ctx = {};
vm.runInNewContext(code.split('// UI')[0] + '\nthis.logic={D,head,series,down,count,split}',ctx,
   {timeout:10000,contextCodeGeneration:{strings:false,wasm:false}});
const {D,head,series,down,count,split} = ctx.logic;
function check(value,target,caseId){
  assert.ok(Math.abs(value-target)<1e-5,caseId+'  '+value+' != '+target);
}
let cases=0;
for(const [name,v] of Object.entries(D.views)){
  const events = D.stocks.flatMap(s=>head(s,v));
  for(let k=0;k<D.rules.length;k++){
    const [r,dd,dr,dm,entered,n,bad,match] = v.summary[k];
    const ref = name+' / '+D.rules[k];
    const downs = down(events,k);
    assert.equal(count(events,e=>e.fills[k][0]>=0),entered,ref);
    assert.equal(downs.n,n,ref);
    assert.equal(downs.bad,bad,ref);
    check(down(events,k,true).rate,match,ref);
    assert.equal(split(events,k).flat().length,events.length);
    const actual=[[],[],[],[]];
    for(const s of D.stocks){
      const values=series(s,v,k);
      let peak=100,minDD=0;
      for(const val of values){
        peak=Math.max(peak,val);
        minDD=Math.min(minDD,100*(val/peak-1));
      }
      const end=values.at(-1)-100;
      check(end,v.accounts[s][k][0],ref+' / '+s);
      check(minDD,v.accounts[s][k][1],ref+' / '+s);
      [end,minDD,end-v.accounts[s][0][0],minDD-v.accounts[s][0][1]].forEach((v,i)=>actual[i].push(v));
      cases++;
    }
    [r,dd,dr,dm].forEach((target,i)=>{
      const sorted=actual[i].sort((a,b)=>a-b);
      check(sorted[Math.floor(sorted.length/2)],target,ref);
    });
  }
}
assert.equal(cases,161*32*4);
console.log('종목·조건·구간별 그래프와 수익·낙폭 검증', cases);
