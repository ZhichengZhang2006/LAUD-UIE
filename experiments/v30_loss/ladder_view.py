"""Offline interactive comparison and weight curves. Requires ladder_report.py outputs."""
from pathlib import Path
import csv,json
out=Path('reports/ablation_v30/loss_ladder')
summary=list(csv.reader((out/'综合结果.csv').read_text(encoding='utf-8-sig').splitlines()))[1:]
seq={}
for row in list(csv.reader((out/'逐轮权重.csv').read_text(encoding='utf-8-sig').splitlines()))[1:]:
    seq.setdefault(int(row[1]),[]).append(list(map(float,row[3:10])))
assert all(len(v)==150 for v in seq.values())
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WaveAxial-UIE · 损失消融</title>
<style>
body{font:16px/1.62 "Microsoft YaHei",sans-serif;margin:0;color:#163249;background:#f4f7f8}
main{max-width:1090px;margin:auto;padding:32px 3%}h1,h2{line-height:1.35;margin:10px 0}h1{font-size:29px}h2{font-size:21px}
section{background:white;border:1px solid #dce6ea;border-radius:12px;padding:22px;margin:22px 0}
label,small,p{font-size:14px}small{color:#516779}select{padding:6px;margin:4px 8px 4px 0;font:inherit;color:#163249;border:1px solid #bcced7;border-radius:5px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px 9px}th{background:#e8f0f3}tr:nth-child(even){background:#f6fafb}tr:hover{background:#e5f5f2}
td:nth-child(1),th:first-child{text-align:left}td:first-child{font-weight:600}
svg{width:100%;display:block;min-width:620px}svg text{fill:#42576b;font-size:14px}
input{width:65%;vertical-align:middle}a{color:#006e6c}
</style><main><small>WaveAxial-UIE v3.0　 /　UIEB　 /　WA-Full　 /　种子 42</small>
<h1>减少损失项后，自适应权重能否保持重建质量？</h1>
<p>10 组新增训练，4 组既有对照。每组训练 150 轮。固定四项取得最高测试综合分，自适应四项的测试 LPIPS 最低。按预设验证规则，固定七项仍为首选。</p>
<section><h2>固定与自适应的逐项比较</h2>
<label>评测 <select id="mode"><option>各组选中轮 · 测试集</option><option>第 60 轮 · 测试集</option><option>各组选中轮 · 验证集</option></select></label>
<label>指标 <select id="metric"><option>综合分 ↑</option><option>PSNR (dB) ↑</option><option>SSIM ↑</option><option>LPIPS ↓</option></select></label>
<b style="color:#215c99">● 固定</b>　<b style="color:#b64b1d">● 自适应</b>
<div class="scroll"><svg id="chart" viewBox="0 0 980 300" role="img" aria-label="按损失项数对比两种加权方式"></svg></div>
<small>综合分 = PSNR + 40 × SSIM − 15 × LPIPS。该分数沿用项目选模公式。图中各指标均按数值从下到上递增，LPIPS 越低越好。</small>
<div class="scroll"><table id="data"></table></div>
<p>从 8 项起依次移除 TV、越界、频谱、MSE、Lab、LPIPS、SSIM。减少到 1 项时只保留 Charbonnier。8 项为历史对照，1 项无需在多项间调权。</p></section>
<section><h2>实际训练权重</h2>
<label>方案 <select id="plan"><option>4</option><option>7</option><option>6</option><option>5</option><option>3</option><option>2</option></select>项</label>
<label>第 <b id="ep"></b> 轮 <input type="range" min="1" max="150" value="70" id="epoch"></label>
<div class="scroll"><svg id="weights" viewBox="0 0 980 270" role="img" aria-label="每轮实际权重相对原始系数的倍数"></svg><table id="wt"></table></div>
<p>曲线显示实际系数除以原始满权重系数的倍数。前 5 轮建立参考值，之后以最近 5 轮的训练损失均值相对最初 5 轮的比值调权。LPIPS 在第 20 至 39 轮线性引入。</p></section>
<section><h2>如何解读结果</h2>
<p>四项保留 Charbonnier、SSIM、LPIPS 和 Lab。与固定四项相比，自适应四项的测试 LPIPS 降低 0.00169，PSNR 下降 0.1099 dB。五项比四项多 MSE。固定五项在三项测试均值上均优于当前固定七项，但验证综合分稍低。</p>
<p>验证集筛查相对原八项允许 PSNR 下降 0.15 dB、SSIM 下降 0.002、LPIPS 增加 0.002。固定四项的验证 LPIPS 为 0.12560，超过 0.12492 的上限。排名在新增模型测试前锁定，测试集不参与调权。</p>
<p>每组 89 张测试图。六组同项数对照的综合分差值 95% 配对区间均包含零。单个种子无法评估训练波动，测试集已用于此前的探索性分析。</p>
<a href="综合结果.csv">综合结果 CSV</a>　<a href="逐轮权重.csv">逐轮权重 CSV</a>　<a href="配对差值.csv">配对差值 CSV</a></section></main>
<script>
const rows=ROWS,seq=SEQ,$=id=>document.getElementById(id);
const tx=(x,y,t,a='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+t+'</text>';
function table(id,rs){$(id).innerHTML=rs.map((r,i)=>{let tag=i?'td':'th';return '<tr>'+r.map(v=>'<'+tag+'>'+v+'</'+tag+'>').join('')+'</tr>'}).join('')}
function plot(id,series,N,bottom,top,ticks,dp,marker){
 let html='',X=i=>100+830*i/(N-1),Y=v=>222-194*(v-bottom)/(top-bottom);
 for(let i=0;i<=4;i++){let v=bottom+(top-bottom)*i/4;html+=tx(84,Y(v)+5,v.toFixed(dp),'end')+'<path stroke="#dce6ea" d="M95 '+Y(v)+' H942"/>'}
 for(let [i,t] of ticks)html+=tx(X(i),250,t);
 for(let [col,pts] of series){
 html+='<polyline stroke="'+col+'" fill="none" stroke-width="2.4" points="'+pts.map(([i,v])=>X(i)+','+Y(v)).join(' ')+'"/>';
 for(let [i,v] of pts)if(N<=8||i===marker)html+='<circle fill="'+col+'" cx="'+X(i)+'" cy="'+Y(v)+'" r="4.6"><title>'+v.toFixed(6)+'</title></circle>'
 }
 if(marker!==undefined)html+='<path stroke="#667d8b" stroke-dasharray="4 4" d="M'+X(marker)+' 18 V225"/>';
 $(id).innerHTML=html
}
function render(){
 let m=$('mode').selectedIndex,j=[9,14,4][m],k=[3,0,1,2][$('metric').selectedIndex],pt=r=>[8-Number(r[0]),Number(r[j+k])];
 let vs=rows.map(r=>pt(r)[1]),lo=Math.min(...vs),hi=Math.max(...vs),pad=(hi-lo)*.08;
 plot('chart',[['#215c99',rows.filter(r=>r[1]=='固定').map(pt)],['#b64b1d',rows.filter(r=>r[1]=='自适应').map(pt)]],8,lo-pad,hi+pad,Array.from({length:8},(_,i)=>[i,8-i+' 项']),k>1?4:2);
 table('data',[['损失项数','权重','轮次','PSNR ↑','SSIM ↑','LPIPS ↓','综合分 ↑','验证筛查'],...rows.map(r=>[r[0],r[1],m===1?60:r[3],...[4,5,5,4].map((p,i)=>Number(r[j+i]).toFixed(p)),r[8]])])
}
function weights(){
 let n=$('plan').value,i=Number($('epoch').value)-1,rs=seq[n],names=['Charbonnier','SSIM','MSE','FFT','Lab','LPIPS','越界'],base=[1,.25,.15,.05,.02,.025,.01],colors=['#2558a2','#c04d20','#008776','#9d4895','#9b7300','#5c46ab','#367628'],series=[],labels=[],values=[];
 $('ep').textContent=i+1;
 names.forEach((name,k)=>{if(!rs[149][k])return;series.push([colors[k],rs.map((r,s)=>[s,r[k]/base[k]])]);labels.push('<span style="color:'+colors[k]+'">● '+name+'</span>');values.push(rs[i][k].toFixed(6))});
 plot('weights',series,150,0,2,[1,20,40,60,80,100,120,150].map(t=>[t-1,t+' 轮']),1,i);
 table('wt',[labels,values])
}
$('metric').onchange=$('mode').onchange=render;$('epoch').oninput=$('plan').onchange=weights;render();weights()
</script></html>"""
(out/'自适应损失对比.html').write_text(html.replace("ROWS",json.dumps(summary,ensure_ascii=False)).replace("SEQ",json.dumps(seq)),encoding='utf8')
