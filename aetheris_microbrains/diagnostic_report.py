"""Static fixture report. Only allowlisted observations cross into the page."""

import json
from .measurement_lab import require


def render(report, *, physical=None, calibration=None, panel_inputs=None):
    require(report["synthetic"] is True and report["ok"] is True)
    cases = []
    for c in report["cases"]:
        cases.append(
            dict(
                primary=c["primary"],
                secondary=c["secondary"],
                state=c["classification"],
                normal=c["eligible"],
                closed=c["closure"],
                judge=c["judge"]["closure"],
                matched=c["matched"],
                attempts=[
                    dict(state=a["classification"], accepted=a["eligible"])
                    for a in c.get("attempts", [])
                ],
                steps=[
                    dict(
                        remaining=s["remaining"],
                        choice=s.get("chosen"),
                        outcome=s.get("outcome"),
                    )
                    for s in (c["history"] or {}).get("steps", [])
                ],
            )
        )
    data = json.dumps(cases, allow_nan=False).replace("<", "\\u003c")
    stats = {}
    if physical is not None:
        require(
            physical["status"] == "coverage_only"
            and physical["external_observation"] is True
        )
        require(
            all(
                type(physical[k]) is int and physical[k] >= 0
                for k in ("conditions", "sample_count", "simulation_candidates")
            )
            and physical["conditions"] <= physical["sample_count"]
        )
        stats["physical"] = {
            k: int(physical[k])
            for k in ("conditions", "sample_count", "simulation_candidates")
        }
    if calibration is not None:
        from .core.temporal_evidence import finite

        c = calibration
        require(
            c["provenance"] in ("pinned_events", "unverified_rows")
            and c["automatic_promotion"] is False
            and type(c["version"]) is int
            and c["version"] == 1
            and c["authority"] is False
            and c["status"]
            in ("insufficient_support", "retain_baseline", "review_candidate")
        )
        counts = [c["counts"][k] for k in ("development", "calibration", "evaluation")]
        require(
            all(type(n) is int and n >= 0 for n in counts + [c["missing"]])
            and sum(counts) + c["missing"] <= 20000
        )
        item = dict(
            counts=counts,
            missing=c["missing"],
            status=c["status"],
            origin=c["provenance"],
        )
        if c["status"] != "insufficient_support":
            require(min(counts) >= 2)
            for k in ("raw", "candidate", "constant"):
                require(finite(c[k]) and 0 <= c[k] <= 1)
                item[k] = c[k]
        stats["calibration"] = item
    if panel_inputs is not None:
        from .outcome_panels import panels

        result = panels(**panel_inputs)
        require(result["ok"])
        stats["domains"] = result["panels"]
    return PAGE.replace(
        "__STATS__", json.dumps(stats, allow_nan=False).replace("<", "\\u003c")
    ).replace("__CASES__", data)


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Microbrains · Measurement review</title>
<style>
*{box-sizing:border-box}body{background:#edf1f4;color:#142d3c;font:16px/1.5 system-ui;margin:auto;max-width:980px;padding:4vw}
header{display:flex;justify-content:space-between;color:#126557;font-weight:650;letter-spacing:.08em;font-size:.8rem}
h1{font-size:clamp(2rem,4vw,3rem);line-height:1.1;margin:.6em 0}article,section{background:white;border-radius:14px;padding:1.25rem;margin:16px 0}
select,button{padding:.6em;border:1px solid #9faeba;border-radius:6px;background:white;color:inherit;font:inherit;max-width:100%}
button{cursor:pointer}button:focus,select:focus{outline:3px solid #ce7700}
nav{display:flex;gap:8px;flex-wrap:wrap}strong{color:#115e55}svg{width:100%;font-size:16px}
#state{color:#993f12;font-size:1.3rem;font-weight:bold}li{margin:.5em 0}small{color:#476171}
</style>
<header><span>MICROBRAINS / 0.23.0rc1</span><span>SYNTHETIC · OFFLINE</span></header>
<h1>Can this repair be closed?</h1>
<p id="summary"></p>
<nav><select id="pick" aria-label="Scenario"></select><button id="prev">Previous</button><button id="next">Next</button></nav>
<article aria-live="polite"><div id="state"></div><p id="values"></p>
<svg viewBox="0 0 760 166" role="img" aria-label="Primary and independent readings with uncertainty bounds">
<rect id="band" y="12" height="112" fill="#dbf2e7"/>
<text x="0" y="48">Primary</text><text x="0" y="98">Reference</text>
<g stroke="#134665" stroke-width="7" stroke-linecap="round"><line id="a" y1="43" y2="43"/><line id="b" y1="93" y2="93"/></g>
<text id="low" y="148" text-anchor="middle">33</text><text id="high" y="148" text-anchor="middle">39</text>
</svg><small>Operating band 33–39 m³/h · Both instruments ±0.05 m³/h · Agreement tolerance 0.2</small>
<p id="verdict"></p></article>
<section><strong>Evidence timeline</strong><ol id="steps"></ol></section>
<section id="reports" hidden></section><details><summary>Scope and limitations</summary><p>Each scenario has two variants. The independent decimal judge evaluates synthetic host observations. No device is connected. Closure and normal measurement support are distinct. These cases have no field calibration labels or matched simulation curves.</p></details>
<script>
const rows=__CASES__, el=id=>document.getElementById(id),pick=el('pick');
const stats=__STATS__;
for(const [kind,v] of Object.entries(stats)){
 const section=el('reports');section.hidden=false;
 if(kind==='domains'){
   for(const [name,metrics] of Object.entries(v)){
     const h=document.createElement('h3');h.textContent=name;section.append(h);
     const block=document.createElement('pre');block.style.whiteSpace='pre-wrap';
     block.style.overflowWrap='anywhere';block.textContent=JSON.stringify(metrics,null,2);section.append(block);
   }
   continue
 }
 const p=document.createElement('p');
 p.textContent=kind==='physical'?
 'External sample · '+v.sample_count+' trials / '+v.conditions+' conditions · '+v.simulation_candidates+' candidate simulations · Matching unresolved':
 'Supplied summary (declared '+v.origin+') / '+v.status+' / Development, calibration, evaluation '+v.counts.join(', ')+' / Missing '+v.missing+
 (v.status==='insufficient_support'?' / Each split needs enough observations and both classes.':' / Brier scores baseline '+v.constant+' / raw '+v.raw+' / candidate '+v.candidate);
 section.append(p)
}
const names=['Healthy','Decline','Scale shift','Mixed fault','Boundary','Distorted','Disagreement','Failed retest','Recovery'];
rows.forEach((r,i)=>pick.add(new Option(names[Math.floor(i/2)]+' / '+(i%2?'B':'A'),i)));
el('summary').textContent=rows.filter(r=>r.matched).length+' of '+rows.length+' verdicts matched · '+rows.filter(r=>r.closed&&!r.judge).length+' false closures';
function show(i){
 pick.selectedIndex=(i+rows.length)%rows.length;
 const r=rows[pick.selectedIndex], min=Math.min(r.primary,r.secondary,33)-1, max=Math.max(r.primary,r.secondary,39)+1,x=v=>120+(v-min)*615/(max-min);
 el('state').textContent=r.state.replaceAll('_',' ').toUpperCase();
 el('values').textContent='Primary '+r.primary+' / Reference '+r.secondary+' m³/h';
 el('band').setAttribute('x',x(33));el('band').setAttribute('width',x(39)-x(33));
 el('low').setAttribute('x',x(33));el('high').setAttribute('x',x(39));
 for (const [k,v] of [['a',r.primary],['b',r.secondary]]){el(k).setAttribute('x1',x(v-.05));el(k).setAttribute('x2',x(v+.05))}
 el('verdict').textContent='Normal support '+(r.normal?'yes':'no')+' · Closure '+(r.closed?'accepted':'withheld')+' · Judge '+(r.judge?'accept':'withhold');
 el('steps').replaceChildren();
 for(const text of ['Mutation recorded',...r.steps.map(s=>s.remaining.join(' / ')+(s.choice?' · '+s.choice+' · '+s.outcome:'')),...r.attempts.map((a,i)=>'Measurement '+(i+1)+' / '+a.state+' / '+(a.accepted?'supported':'withheld')),'Maintenance document recorded','Functional check evaluated','Independent verdict '+(r.matched?'matched':'differs')]){
 const node=document.createElement('li');node.textContent=text;el('steps').append(node)}
}
pick.onchange=()=>show(pick.selectedIndex);el('prev').onclick=()=>show(pick.selectedIndex-1);el('next').onclick=()=>show(pick.selectedIndex+1);show(8);
</script></html>"""
