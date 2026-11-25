"use strict";
const data = window.VSG_DATA;
const methods = [
  {id:"mappo_stab",name:"MAPPO-STAB",color:"#087b67"},
  {id:"kang_ppo_adapted",name:"Kang式PPO",color:"#64849a"},
  {id:"yang_sac_adapted",name:"Yang式SAC",color:"#bd9563"},
  {id:"fixed_default",name:"固定原参数",color:"#a7b7b2"}
];
const metrics = {
  recovered_rate:{label:"恢复率",unit:"%",factor:100,digits:2},
  survived_rate:{label:"存活率",unit:"%",factor:100,digits:2},
  restricted_mean_time_s:{label:"限制平均恢复时间",unit:" s",factor:1,digits:2},
  abnormal_mean_s:{label:"异常累计时间",unit:" s",factor:1,digits:2},
  frequency_ise_mean_hz2_s:{label:"频率 ISE",unit:" Hz²s",factor:1,digits:3}
};
const $ = s => document.querySelector(s);
const fmt = (v,m) => (v*m.factor).toFixed(m.digits);
function renderChart(key){
  const metric=metrics[key];
  $("#chart-title").textContent=metric.label;
  const max=key.endsWith("_rate")?100:Math.max(...methods.map(m=>data.summary[m.id][key].mean))*1.15;
  $("#bar-chart").innerHTML=methods.map(m=>{
    const value=data.summary[m.id][key].mean;
    const scaled=value*metric.factor;
    return `<div class="bar-row"><span>${m.name}</span><div class="bar-track"><div class="bar-fill" style="width:${scaled/max*100}%;background:${m.color}"></div></div><strong>${fmt(value,metric)}${metric.unit}</strong></div>`;
  }).join("");
}
$("#metric-select").addEventListener("change",e=>renderChart(e.target.value));
$("#method-table").innerHTML=methods.map(m=>`<tr class="${m.id==="mappo_stab"?"highlight":""}"><td><span class="method-label">${m.name}</span><span class="method-id">${m.id}</span></td>${Object.keys(metrics).map(key=>{
  const v=data.summary[m.id][key],metric=metrics[key];
  return `<td>${fmt(v.mean,metric)}${metric.unit}${v.std===null?"":` ± ${fmt(v.std,metric)}`}</td>`;
}).join("")}</tr>`).join("");
// The visual table puts abnormal time before ISE, matching metrics insertion order.
function groupOf(s){return s.includes("_fault")?"fault":s.includes("_island")?"island":s.includes("_source")?"source":"load";}
function sceneName(s){
  const e=s.events[0];
  if(groupOf(s.id)==="fault")return `母线${e.target} · 三相接地短路 ${Math.round((e.off_s-e.on_s)*1000)} ms`;
  if(groupOf(s.id)==="island")return "母线11预增载0.3 MW → 外源退出";
  if(groupOf(s.id)==="source")return "母线18 · 源功率给定 −0.3 MW";
  return `母线${e.target} · +${e.amplitude} MW ${e.off_s?"脉冲5 s":"持续增载"}`;
}
function renderEvents(group){
  const cases=data.cases.filter(c=>group==="all"||groupOf(c.scenario)===group);
  $("#event-summary").innerHTML=methods.slice(0,3).map(m=>{
    const rows=cases.filter(c=>c.method===m.id),good=rows.filter(c=>c.recovered).length;
    return `<div>${m.name}<strong>${good}<small> / ${rows.length}</small></strong>恢复评价次数</div>`;
  }).join("");
  $("#case-table").innerHTML=data.scenarios.filter(s=>group==="all"||groupOf(s.id)===group).map(s=>`<tr><td>${sceneName(s)}</td><td>${s.integration_us} μs</td>${methods.slice(0,3).map(m=>{
    const rows=data.cases.filter(c=>c.scenario===s.id&&c.method===m.id),good=rows.filter(c=>c.recovered).length;
    return `<td class="${good?"count-good":"count-zero"}">${good} / ${rows.length}</td>`;
  }).join("")}</tr>`).join("");
}
document.querySelectorAll("[data-group]").forEach(button=>button.addEventListener("click",()=>{
  document.querySelectorAll("[data-group]").forEach(b=>{b.classList.toggle("active",b===button);b.setAttribute("aria-pressed",String(b===button));});
  renderEvents(button.dataset.group);
}));
const stages=[
  ["同一任务，明确电气事件身份","地图、初态、负荷或故障事件、观察时域与成功阈值共同构成场景。训练、验证、测试按电气身份检查互斥，事件标签和采样步长的变化不会自动生成新的独立工况。"],
  ["EnvPool并行采样，独立模型数值核验","C++后端在每个环境中推进完整电网；原39稠密后端采用harmonic FOH电气状态转移与VSG预测校正。OpenModelica提供独立物理参照，资格与具体模型、场景、控制器和源码版本绑定。"],
  ["从原始轨迹，计算一致的任务标签","保存频率、相角、功率、电压、电流与在线状态；根据实际清除时刻计算恢复指标。数值无效与真实物理失败分别记录，避免把求解错误当作控制失败。"],
  ["策略调节本机M/D，验证选择后冻结测试","每台VSG输出惯量与阻尼动作。33节点方法实验采用基准参数0.25–4倍范围及因果平滑；仅使用验证集选择检查点，测试结果不参与调参。固定、PPO、SAC和MAPPO-STAB共享任务评价。"]
];
function showStage(index){
  $("#arch-detail").innerHTML=`<b>${stages[index][0]}</b>${stages[index][1]}`;
  $("#arch-detail").setAttribute("aria-labelledby",`arch-tab-${index}`);
  document.querySelectorAll("[data-arch]").forEach(b=>{const active=Number(b.dataset.arch)===index;b.classList.toggle("selected",active);b.setAttribute("aria-selected",String(active));b.tabIndex=active?0:-1;});
}
document.querySelectorAll("[data-arch]").forEach(b=>{
  b.addEventListener("click",()=>showStage(Number(b.dataset.arch)));
  b.addEventListener("keydown",e=>{
    if(!["ArrowRight","ArrowLeft","Home","End"].includes(e.key))return;
    e.preventDefault();const n=e.key==="Home"?0:e.key==="End"?3:(Number(b.dataset.arch)+(e.key==="ArrowRight"?1:3))%4;
    showStage(n);$(`[data-arch="${n}"]`).focus();
  });
});
let speedConfig="50";
function renderSpeed(){
  const rows=speedConfig==="50"?data.speed50:data.speed8;
  const values=rows.map(r=>r.simulated_ms_per_wall_s),low=Math.min(...values),high=Math.max(...values);
  $("#speed-value").textContent=`${Math.round(low).toLocaleString("en-US")}–${Math.round(high).toLocaleString("en-US")}`;
  const physical=Number($("#physical-seconds").value);
  $("#physical-label").textContent=physical.toLocaleString("en-US")+" s";
  $("#wall-time").textContent=`${(physical*1000/high/60).toFixed(2)}–${(physical*1000/low/60).toFixed(2)} 分钟`;
}
document.querySelectorAll("[data-speed]").forEach(button=>button.addEventListener("click",()=>{
  speedConfig=button.dataset.speed;
  document.querySelectorAll("[data-speed]").forEach(b=>{b.classList.toggle("active",b===button);b.setAttribute("aria-pressed",String(b===button));});renderSpeed();
}));
$("#physical-seconds").addEventListener("input",renderSpeed);
showStage(0);renderChart("recovered_rate");renderEvents("all");renderSpeed();
