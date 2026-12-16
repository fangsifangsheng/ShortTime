import {PriceChart} from './chart.js?v=20261217-6';
import {date, displayZone, signalTime} from './time.js?v=20261217-6';

function entryYear(trade) {
    return date(trade.entryTime).slice(0,4);
}

// Snapshot year buckets use UTC. Group closed trades by the year shown in the journal.
function yearlyStats(trades) {
    const groups=new Map();
    for (const trade of trades) {
        if (trade.exitTime==null) continue;
        const year=entryYear(trade);
        if (!groups.has(year)) groups.set(year,[]);
        groups.get(year).push(trade);
    }
    return [...groups].map(([label,rows])=>{
        const count=rows.length;
        const moves=rows.map(t=>t.marketPct).sort((a,b)=>a-b);
        const middle=Math.floor(count/2);
        return {
            label, count,
            net:rows.reduce((total,t)=>total+t.net,0),
            winPct:100*rows.filter(t=>t.net>0).length/count,
            downPct:100*moves.filter(move=>move<0).length/count,
            medianMove:count%2 ? moves[middle] : (moves[middle-1]+moves[middle])/2,
        };
    });
}

async function main(){
    const $=q=>document.querySelector(q);
    const nf=new Intl.NumberFormat('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
    const number=x=>x==null?'—':nf.format(x);
    const signed=x=>x==null?'—':(x>0?'+':'')+number(x);
    const pct=x=>x==null?'—':number(x)+'%';
    const signClass=x=>x>0?'pos':x<0?'neg':'';
    const duration=m=>m>=1440?`${Math.floor(m/1440)}天 ${Math.floor(m%1440/60)}时${m%60?' '+m%60+'分':''}`:
        (m>=60?`${Math.floor(m/60)}时${m%60?' '+m%60+'分':''}`:`${m}分`);
    const reasons={A:'4H 黄上',D:'4H 白绿金叉',OPEN:'样本末未平仓'};
    const reasonLabel=code=>code.split('+').map(part=>reasons[part]??part).join('、');
    const error=err=>{$('#error').hidden=false;$('#error').textContent=err.message||String(err);};
    const get=async (url,options)=>{const r=await fetch(url,options);if(!r.ok) throw Error(`无法读取 ${url} (${r.status})`);return r.json();};
    // Only this pointer changes in place. Each published run has its own URLs.
    const readCurrent=()=>get('data/current.json',{cache:'no-store'});
    const current=await readCurrent();
    const markets=current.markets??{BTCUSDT:current.manifest};
    const url=new URL(location.href);
    const requested=url.searchParams.get('symbol');
    const symbol=Object.hasOwn(markets,requested)?requested:'BTCUSDT';
    const asset=symbol.replace(/USDT$/,'');
    const selector=$('#symbol');
    selector.replaceChildren(...Object.keys(markets).map(s=>new Option(s.replace(/USDT$/,''),s)));
    selector.value=symbol;
    selector.onchange=()=>{
        url.searchParams.set('symbol',selector.value);
        location.assign(url);
    };
    window.addEventListener('pageshow',()=>{selector.value=symbol;});
    document.addEventListener('visibilitychange',async()=>{
        if(document.hidden) return;
        try {
            const latest=await readCurrent();
            const path=latest.markets?.[symbol]??latest.manifest;
            if(path && path!==markets[symbol]) location.reload();
        } catch(err) {
            console.warn('复盘快照检查失败',err);
        }
    });
    const manifestUrl=new URL('data/'+markets[symbol],location.href);
    const manifest=await get(manifestUrl);
    if(manifest.schema!==7||manifest.symbol!==symbol) throw Error('行情标的或数据版本不匹配');
    $('h1').textContent=`${asset} 空环境复盘`;
    document.title=`ShortTime · ${$('h1').textContent}`;
    $('#pair').innerHTML=`${asset} <span>/ USDT</span>`;
    $('.coin').textContent=asset==='ETH'?'Ξ':'₿';
    $('.coin').classList.toggle('eth',asset==='ETH');
    $('#plot').setAttribute('aria-label',`${asset} K 线与空单持仓区间`);
    const names=Object.fromEntries(manifest.variants.map(v=>[v.id,`${v.versionCode} · ${v.name}`]));
    let report,chosen,page=0,tab='history',requestId=0;
    const pageSize=10;
    const chart=new PriceChart($('#plot'),manifest,manifestUrl,(tr,narrow)=>{
        selectTrade(tr,narrow?'zoom':'pick').catch(error);
    },error);
    const periods=Object.keys(manifest.candles);
    function renderPeriods(){
        $('#periods').innerHTML=periods.map(p=>`<button aria-pressed="${chart.period===p}" class="${chart.period===p?'active':''}" data-period="${p}">${p}</button>`).join('');
    }
    $('#periods').onclick=async e=>{
        const p=e.target.closest('[data-period]')?.dataset.period;
        if(!p) return;
        try{const pending=chart.change(p);renderPeriods();await pending;}catch(err){error(err);}
    };
    $('#ma').onclick=()=>{
        const show=$('#ma').getAttribute('aria-pressed')!=='true';
        $('#ma').setAttribute('aria-pressed',show);$('#averages').hidden=!show;chart.toggleMA(show);
    };
    $('#focus').onclick=()=>{if(chosen) chart.focus(chosen).catch(error);};
    function renderRules(){
        const yellow=report.weeklyFilters.includes('ema21');
        const white=report.weeklyFilters.includes('sma60');
        const weekEntry=[yellow&&'周黄下',white&&'周白下','周 DIF 降'].filter(Boolean).join('、');
        const yellowRule=yellow?'周黄下要求临时周收盘严格低于临时周 EMA21。':'';
        const whiteRule=white?'周白下要求临时周收盘严格低于周 SMA60，以此前 59 根完整周收盘和本次临时周收盘取算术平均。':'';
        const whiteHistory=white?`周 SMA60 另用了从 ${date(manifest.weeklySmaHistoryStart).slice(0,10)} 起的完整周收盘。`:'';
        $('#sample').textContent=`${date(manifest.start)} 至 ${date(manifest.end)} ${displayZone}　·　入场每 1H 检查 · 离场每 4H 检查`;
        $('#methodText').innerHTML=[
        `<b>入场</b>　每根 1H 收线检查入场条件。${weekEntry}，日线黄下、黄白死叉且 DIF 降，4H 黄下、黄白死叉、白绿死叉且 MACD 死叉，1H 黄绿、白绿均为死叉。1H MA200 下降，要求最新已收 1H 的 SMA200 严格低于上一根。整点刚收完的 15M 线须满足黄白死叉，即 EMA21 严格低于 SMA60。空仓且完整条件由假变真时开空。`,
        `<b>指标取值</b>　每日 08:00（${displayZone}），用刚收完的日线标记价收盘作为临时周收盘，更新周线指标。${yellowRule}${whiteRule}日 DIF 每根 4H 收线更新。周、日 DIF 分别与采样时上一完整周、日的 DIF 比较。各项取值沿用至下一次采样。临时日收盘、日 EMA21 和日 SMA60 在每根 4H 收线更新。每根 1H 收线用当小时的收盘价更新临时 4H 入场指标，4H 和 1H 的白线须同时低于各自的绿线。黄、白、绿为 EMA21、SMA60、SMA200。MACD 为 8、16、11，信号线为 SMA11。`,
        `<b>离场</b>　每根完整 4H 收线检查黄上（收盘价 > EMA21）和白绿金叉（SMA60 > SMA200）。首个满足条件的时点平仓，同刻成立的条件全部列入逐笔记录。`,
        `<b>成交与成本</b>　图表和信号为 Binance USDⓈ-M ${symbol} 标记价。信号收盘确认，下一根 1M 合约成交价开盘近似成交。每个标的独立使用初始 10,000 USDT，1 倍名义仓位，按当时权益定量，单边手续费 0.04%，滑点为零，按历史费率结算。净收益率包含期末持仓按最后一分钟标记价收盘估值的盈亏。`,
        `<b>统计</b>　区间下跌率以平仓成交价低于开仓成交价的已平仓笔数计算。收益率与分钟收盘盯市回撤包含手续费和资金费。最大有利与不利波动用持仓期间合约成交价高低点。分组按入场年份或实际离场原因统计。`,
        `<b>时间与数据</b>　复盘页按北京时间（${displayZone}）显示，回测按 UTC 划分 K 线。核心指标从 ${date(manifest.warmup)} 起预热。${whiteHistory}正式样本共 ${manifest.fundingEvents.toLocaleString()} 次资金费结算。资金费缺结算标记价时使用当分钟标记价开盘。页面可离线使用本地已生成的快照。`
        ].map(s=>`<p>${s}</p>`).join('');
        if(manifest.missingMarkMinutes){
            const note=document.createElement('p');
            note.textContent=`标记价缺失 ${manifest.missingMarkMinutes} 分钟，缺失时段均为空仓。受影响的 K 线优先采用币安对应周期原始数据。`;
            if(manifest.missingFiveOpens?.length){
                note.textContent+=`5M 均线跳过 ${manifest.missingFiveOpens.map(date).join('、')} ${displayZone} 开始的缺失 K 线。`;
            }
            $('#methodText').append(note);
        }
    }
    $('#method').onclick=()=>$('#methodBox').showModal();
    function metrics(){
        const s=report.summary;
        const open=s.openCount?report.trades.at(-1):null;
        const cards=[['净收益率',signed(s.totalPct)+'%',signClass(s.totalPct)],['最大回撤',pct(s.maxDD),''],
            ['已平仓交易',String(s.count),''],['区间下跌率',pct(s.downPct),''],['持仓时间占比',pct(s.exposure),''],
            ['持仓净盈亏 · USDT',open?signed(open.net):'空仓',signClass(open?.net)]];
        $('#metrics').innerHTML=cards.map(([title,value,cls])=>`<div class="metric"><span>${title}</span><strong class="${cls}">${value}</strong></div>`).join('');
    }
    function detail(){
        $('#prev').disabled=!chosen||chosen.id===1;
        $('#next').disabled=!chosen||chosen.id===report.trades.length;
        $('#focus').disabled=!chosen;
        if(!chosen){$('#detailBody').innerHTML='<p class="empty">当前版本没有交易。</p>';return;}
        const t=chosen,f=t.facts,e=t.exitFacts;
        const trend=f.ma200Falling;
        const fourEvidence=e?.fourClose!=null?`<p>${date(t.exitTime)} ${displayZone} 收完 4H 线。收盘价 ${number(e.fourClose)}，黄 EMA21 ${number(e.fourEma21)}。4H 黄上${e.fourClose>e.fourEma21?'成立':'未成立'}。</p>
            <p>白 SMA60 ${number(e.fourSma60)}，绿 SMA200 ${number(e.fourSma200)}。4H 白绿金叉${e.fourSma60>e.fourSma200?'成立':'未成立'}。</p>`:'';
        const wb=f.weeklyBelow;
        const small=f.smallFilter;
        const fact=(title,value,cls='')=>`<div><span>${title}</span><strong class="${cls}">${value}</strong></div>`;
        const priceEvent=(name,time,price)=>`<li><div><span>${name}</span><time>${date(time)}</time></div><strong>${number(price)}</strong></li>`;
        $('#detailBody').innerHTML=`
        <div class="tradetag"><b>#${String(t.id).padStart(3,'0')}</b><span class="pill">${t.exitTime?'已平仓':'未平仓'} · 做空</span></div>
        <ul class="events">${priceEvent('开仓',t.entryTime,t.entryPrice)}${priceEvent(t.exitTime?'平仓':'期末估值',t.markedUntil,t.valuationPrice)}</ul>
        <div class="facts">${fact('单笔净收益',signed(t.netPct)+'%',signClass(t.netPct))}${fact('持仓时长',duration(t.holdMin))}
        ${fact('最大有利波动',pct(t.mfe),'pos')}${fact('最大不利波动',pct(t.mae),'neg')}</div>
        <p class="detailnote"><strong>离场</strong>　${reasonLabel(t.reason)}</p>
        <details id="entryDetails"><summary>入场依据 · ${names[report.id]}</summary>
        <p><b>1H MA200 下降</b>${displayZone}<br>${date(trend.sampleTime)}　${trend.sma200.toFixed(5)}<br>${date(trend.sampleTime-3600)}　${trend.previous.toFixed(5)}</p>
        <p><b>1W</b>临时 DIF ${number(f.week[0])} &lt; 前周 ${number(f.week[1])}，采样 ${date(f.difSampleTime.week)} ${displayZone}。</p>
        ${report.weeklyFilters.includes('ema21')?`<p><b>周黄下</b>${date(wb.sampleTime)} ${displayZone} 收完 1D 线时，临时周收盘 ${number(wb.close)} &lt; 周 EMA21 ${number(wb.ema21)}。</p>`:''}
        ${report.weeklyFilters.includes('sma60')?`<p><b>周白下</b>${date(wb.sampleTime)} ${displayZone} 收完 1D 线时，临时周收盘 ${number(wb.close)} &lt; 周 SMA60 ${number(wb.sma60)}。</p>`:''}
        <p><b>1D</b>临时收盘 ${number(f.day[0])} &lt; 黄 ${number(f.day[1])} &lt; 白 ${number(f.day[2])}，采样 ${date(f.dayPriceSampleTime)} ${displayZone}。临时 DIF ${number(f.day[3])} &lt; 前日 ${number(f.day[4])}，采样 ${date(f.difSampleTime.day)} ${displayZone}。</p>
        <p><b>4H</b>临时收盘 ${number(f.four[0])} &lt; 黄 ${number(f.four[1])} &lt; 白 ${number(f.four[2])}。DIF ${number(f.four[3])} &lt; 信号线 ${number(f.four[4])}。</p>
        <p><b>1H 黄绿死叉</b>${date(f.sampleTime)} ${displayZone} 收线，黄 EMA21 ${number(f.hour[0])} &lt; 绿 SMA200 ${number(f.hour[2])}。</p>
        ${f.fourWhiteGreen?`<p><b>4H 白绿死叉</b>${date(f.sampleTime)} ${displayZone} 按 1H 收盘更新，临时 4H 白 SMA60 ${number(f.fourWhiteGreen.sma60)} &lt; 绿 SMA200 ${number(f.fourWhiteGreen.sma200)}。</p>`:''}
        ${report.whiteGreenEntry?.includes('1H')?`<p><b>1H 白绿死叉</b>${date(f.sampleTime)} ${displayZone} 收线，白 SMA60 ${number(f.hour[1])} &lt; 绿 SMA200 ${number(f.hour[2])}。</p>`:''}
        <p><b>15M</b>${date(small.sampleTime)} ${displayZone} 收线，黄 EMA21 ${number(f.small[0])} &lt; 白 SMA60 ${number(small.sma)}，黄白死叉成立。</p></details>
        <details><summary>离场依据与成交明细</summary>${fourEvidence}
        <p>入场信号 ${signalTime(t.entrySignalMs)} ${displayZone}${t.exitSignalMs?`<br>离场信号 ${signalTime(t.exitSignalMs)} ${displayZone}`:''}</p>
        <p>区间 ${asset} ${signed(t.marketPct)}% · 毛盈亏 ${signed(t.gross)} USDT<br>手续费 ${number(t.fees)} · 资金费 ${signed(t.funding)} USDT<br>单笔净盈亏 ${signed(t.net)} USDT</p></details>`;
    }
    function filterTrades(){
        const year=$('#year').value,why=$('#reason').value;
        return report.trades.filter(t=>(!year||entryYear(t)===year)&&(!why||t.reason===why)).reverse();
    }
    function renderTable(){
        $('#historyTab').classList.toggle('selected',tab==='history');
        $('#statsTab').classList.toggle('selected',tab==='stats');
        $('#filters').hidden=tab==='stats';
        $('#pager').hidden=tab==='stats';
        const table=(heads,body)=>`<div class="scroll"><table><thead><tr>${heads.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table></div>`;
        if(tab==='stats'){
            const group=(label,data)=>`<h3 class="group">${label}</h3>`+table(['分组','已平仓','净盈亏 USDT','胜率','区间下跌率',`${asset} 涨跌中位数`],data.map(r=>
                `<tr><td>${reasonLabel(r.label)}</td><td>${r.count}</td><td class="${signClass(r.net)}">${signed(r.net)}</td><td>${pct(r.winPct)}</td><td>${pct(r.downPct)}</td><td>${signed(r.medianMove)}%</td></tr>`).join(''));
            const comparison=table(['策略版本','条件成立小时','由假变真次数','实际开仓','净收益率','最大回撤'],manifest.variants.map(v=>{
                const s=v.summary;
                return `<tr><td>${names[v.id]}</td><td>${s.qualifiedHours}</td><td>${s.entryEdges}</td><td>${s.count+s.openCount}</td><td class="${signClass(s.totalPct)}">${signed(s.totalPct)}%</td><td>${pct(s.maxDD)}</td></tr>`;
            }).join(''));
            $('#table').innerHTML='<h3 class="group">策略汇总</h3>'+comparison+group('全部已平仓交易',[{label:'总计',...report.summary}])+group('按离场原因',report.reasons)+group(`按入场年份（${displayZone}）`,yearlyStats(report.trades));
            return;
        }
        const rows=filterTrades(),pages=Math.max(1,Math.ceil(rows.length/pageSize));
        page=Math.min(page,pages-1);
        $('#table').innerHTML=rows.length?table(['交易',`开仓 ${displayZone}`,`平仓 ${displayZone}`,'持仓时长','离场原因',`区间 ${asset}`,'净收益率','净盈亏 USDT'],rows.slice(page*pageSize,(page+1)*pageSize).map(t=>
            `<tr data-id="${t.id}" class="${t.id===chosen?.id?'chosen':''}"><td><button aria-label="查看交易 ${t.id}">#${String(t.id).padStart(3,'0')}</button></td><td>${date(t.entryTime)}</td><td>${t.exitTime?date(t.exitTime):'未平仓'}</td><td>${duration(t.holdMin)}</td><td>${reasonLabel(t.reason)}</td><td>${signed(t.marketPct)}%</td><td class="${signClass(t.netPct)}">${signed(t.netPct)}%</td><td>${signed(t.net)}</td></tr>`).join('')):'<p class="empty">当前筛选下没有交易。</p>';
        $('#pager').innerHTML=`<span>共 ${rows.length} 笔 · ${page+1} / ${pages} 页</span><button data-d="-1" ${page?'':'disabled'}>上一页</button><button data-d="1" ${page+1<pages?'':'disabled'}>下一页</button>`;
    }
    async function selectTrade(t,action='focus'){
        if(!t) return;
        chosen=t;chart.pick(t);
        if(!filterTrades().includes(t)){$('#year').value='';$('#reason').value='';}
        page=Math.max(0,Math.floor(filterTrades().indexOf(t)/pageSize));
        detail();renderTable();
        if(action==='zoom'){
            const pending=chart.focus(t,periods[0]);
            renderPeriods();await pending;
        }else if(action==='focus') await chart.focus(t);
    }
    $('#table').onclick=e=>{
        const row=e.target.closest('tr[data-id]');if(row) selectTrade(report.trades[Number(row.dataset.id)-1]).catch(error);
    };
    $('#pager').onclick=e=>{const d=e.target.closest('[data-d]');if(d&&!d.disabled){page+=Number(d.dataset.d);renderTable();}};
    $('#year').onchange=$('#reason').onchange=()=>{page=0;renderTable();};
    $('#historyTab').onclick=()=>{tab='history';renderTable();};
    $('#statsTab').onclick=()=>{tab='stats';renderTable();};
    $('#prev').onclick=()=>selectTrade(report.trades[chosen.id-2]).catch(error);
    $('#next').onclick=()=>selectTrade(report.trades[chosen.id]).catch(error);
    async function loadVariant(variantId){
        const id=++requestId,variant=manifest.variants.find(v=>v.id===variantId);
        const data=await get(new URL(variant.file,manifestUrl));
        if(id!==requestId) return;
        if(data.symbol && data.symbol!==symbol) throw Error('逐笔记录与行情标的不匹配');
        const prior=chosen?.entryTime;
        report=data;
        // Older snapshots predate the filter metadata.
        report.weeklyFilters??=['ema21','sma60'];
        renderRules();
        chosen=prior?report.trades.reduce((a,b)=>!a||Math.abs(b.entryTime-prior)<Math.abs(a.entryTime-prior)?b:a,null):report.trades.at(-1);
        chart.setTrades(report.trades,chosen);
        const years=[...new Set(report.trades.map(entryYear))].reverse();
        $('#year').innerHTML='<option value="">全部</option>'+years.map(year=>`<option>${year}</option>`).join('');
        $('#reason').innerHTML='<option value="">全部</option>'+[...new Set(report.trades.map(t=>t.reason))].sort().map(r=>`<option value="${r}">${reasonLabel(r)}</option>`).join('');
        metrics();renderPeriods();detail();page=0;renderTable();
        if(chosen) await selectTrade(chosen);
        else await chart.window(chart.period,manifest.end-7*86400,14*86400);
    }
    $('#variant').onchange=e=>loadVariant(e.target.value).catch(error);
    $('#variant').replaceChildren(...manifest.variants.map(v=>new Option(names[v.id],v.id)));
    await loadVariant($('#variant').value);
}

main().catch(err=>{const el=document.querySelector('#error');el.hidden=false;el.textContent=err.message||String(err);document.querySelector('#load').hidden=true;});
