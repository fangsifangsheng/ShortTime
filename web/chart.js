import {chartTime, date, formatChartTime} from './time.js?v=20261217-6';

const steps = {'5M':300, '15M':900, '1H':3600, '4H':14400, '1D':86400};

export class PriceChart {
    constructor(host, manifest, baseUrl, onPick, onError) {
        this.host = host;
        this.manifest = manifest;
        this.url = baseUrl;
        this.onPick = onPick;
        this.onError = onError;
        this.cache = new Map();
        this.token = 0;
        this.period = '4H';
        this.rows = [];
        this.trades = [];
        this.version = 0;
        this.digits = new Intl.NumberFormat('en-US', {minimumFractionDigits:2,maximumFractionDigits:2});
        const lib = window.LightweightCharts;
        this.chart = lib.createChart(host, {
            autoSize:true, layout:{background:{type:'solid',color:'#15191c'},textColor:'#a2aaac',fontFamily:'Consolas, monospace',fontSize:11,attributionLogo:true},
            grid:{vertLines:{color:'#202629'},horzLines:{color:'#252b2e'}},
            timeScale:{borderColor:'#303638',timeVisible:true,secondsVisible:false,minBarSpacing:0.5},
            rightPriceScale:{borderColor:'#303638',scaleMargins:{top:.10,bottom:.10}},
            localization:{locale:'en-GB',timeFormatter:formatChartTime},
            crosshair:{mode:lib.CrosshairMode.Normal,vertLine:{color:'#8a877a'},horzLine:{color:'#8a877a'}},
        });
        this.series = this.chart.addSeries(lib.CandlestickSeries,{
            upColor:'#73c8ac',downColor:'#df827b',wickUpColor:'#73c8ac',wickDownColor:'#df827b',
            borderVisible:false,priceLineVisible:false,lastValueVisible:true,
        });
        this.lines = ['#d3ae62','#e6e4dc','#71b090'].map(color=>this.chart.addSeries(lib.LineSeries,{
            color,lineWidth:1,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false,visible:true,
        }));
        const renderer = {draw:target=>target.useMediaCoordinateSpace(scope=>this.drawBands(scope))};
        const view = {zOrder:()=>'bottom',renderer:()=>renderer};
        this.series.attachPrimitive({attached:args=>{this.redraw=args.requestUpdate;},paneViews:()=>[view]});
        this.axis = this.chart.timeScale();
        this.axis.subscribeVisibleLogicalRangeChange(range=>this.onRange(range));
        this.chart.subscribeCrosshairMove(p=>{
            this.quote(p.seriesData.has(this.series) ? this.rows[p.logical] : this.lastVisible());
        });
        this.chart.subscribeClick(p=>{
            if (!p.point || !this.rows.length) return;
            const x=p.point.x;
            let best=null, distance=Infinity;
            for (const tr of this.trades) {
                const [l,r]=this.coordinates(tr);
                if (x<l-2 || x>r+2) continue;
                const d=Math.abs(x-(l+r)/2);
                if (d<distance) {best={tr,narrow:r-l<5};distance=d;}
            }
            if (best) this.onPick(best.tr,best.narrow);
        });
    }
    get step() {return steps[this.period];}
    coordinates(tr) {
        // Lightweight Charts accepts integer logical indices. Interpolate inside the candle slot.
        const origin=this.axis.logicalToCoordinate(0);
        if (origin==null) return [null,null];
        const spacing=this.axis.logicalToCoordinate(1)-origin;
        const project=t=>origin+((t-this.first)/this.step-.5)*spacing;
        return [project(tr.entryTime),project(tr.markedUntil)];
    }
    drawBands({context:ctx,mediaSize:{height,width}}) {
        if (!this.rows.length) return;
        ctx.save();
        for (const tr of this.trades) {
            const [left,right]=this.coordinates(tr);
            if (left==null || right<0 || left>width) continue;
            const chosen=tr.id===this.active?.id;
            ctx.fillStyle=chosen?'rgba(224,98,92,.17)':'rgba(224,98,92,.12)';
            ctx.fillRect(left,0,Math.max(1,right-left),height);
            ctx.strokeStyle=chosen?'#d47870':'#985a58';
            ctx.lineWidth=1;
            for (const [x,dash] of [[left,false],[right,tr.reason==='OPEN']]) {
                ctx.setLineDash(dash?[4,4]:[]);
                ctx.beginPath();ctx.moveTo(Math.round(x)+.5,0);ctx.lineTo(Math.round(x)+.5,height);ctx.stroke();
            }
        }
        ctx.restore();
    }
    setTrades(trades,active) {
        this.trades=trades;
        this.pick(active);
    }
    pick(tr) {this.active=tr;this.redraw?.();}
    toggleMA(enabled) {this.lines.forEach(s=>s.applyOptions({visible:enabled}));}
    lastVisible() {
        const range=this.axis.getVisibleLogicalRange();
        if (!range || !this.rows.length) return null;
        return this.rows[Math.max(0,Math.min(this.rows.length-1,Math.floor(range.to)))];
    }
    quote(row) {
        const el=document.querySelector('#ohlc');
        if (!row || row[1]==null) {el.textContent='';return;}
        const labels=['开','高','低','收'];
        el.innerHTML=`<span>${date(row[0])}</span>`+
            labels.map((l,i)=>`<span>${l} <b>${this.digits.format(row[i+1])}</b></span>`).join('');
    }
    times(range=this.axis.getVisibleLogicalRange()) {
        if (!range || !this.rows.length) return null;
        return [this.first+range.from*this.step,this.first+range.to*this.step];
    }
    async focus(tr,period=this.period) {
        const middle=(tr.entryTime+tr.markedUntil)/2;
        const span=Math.max(85*steps[period],(tr.markedUntil-tr.entryTime)*1.8);
        await this.window(period,middle,span);
    }
    async change(period) {
        const current=this.times();
        const middle=current?(current[0]+current[1])/2:(this.manifest.start+this.manifest.end)/2;
        const nextStep=steps[period];
        const span=current?Math.min(420*nextStep,Math.max(55*nextStep,current[1]-current[0])):100*nextStep;
        await this.window(period,middle,span);
    }
    getChunk(chunk) {
        if (!this.cache.has(chunk.file)) {
            const req=fetch(new URL(chunk.file,this.url)).then(r=>{
                if (!r.ok) throw Error(`行情读取失败 (${r.status})`);
                return r.json();
            }).catch(err=>{this.cache.delete(chunk.file);throw err;});
            this.cache.set(chunk.file,req);
        }
        return this.cache.get(chunk.file);
    }
    applyRows(blocks,lo,hi) {
        this.rows=blocks.flat();
        this.first=this.rows[0][0];
        this.lo=lo;this.hi=hi;
        // Keep raw rows and trade coordinates on the same UTC timeline.
        this.series.setData(this.rows.map(([timestamp,open,high,low,close])=>{
            const time=chartTime(timestamp);
            return open==null ? {time} : {time,open,high,low,close};
        }));
        this.lines.forEach((line,i)=>line.setData(this.rows.filter(r=>r[5+i]!=null).map(r=>({time:chartTime(r[0]),value:r[5+i]}))));
        this.redraw?.();
    }
    async window(period,middle,span) {
        clearTimeout(this.timer);
        const token=++this.token;
        this.loading=true;
        document.querySelector('#load').hidden=false;
        this.period=period;
        const chunks=this.manifest.candles[period];
        const min=chunks[0].start,max=this.manifest.end+this.step;
        const from=Math.max(min,Math.min(middle-span/2,max-span));
        const to=Math.min(max,from+span);
        let lo=chunks.findIndex(c=>c.end>from);
        let hi=chunks.findIndex(c=>c.end>to);
        lo=Math.max(0,lo-1);hi=hi<0?chunks.length-1:Math.min(chunks.length-1,hi+1);
        try {
            const blocks=await Promise.all(chunks.slice(lo,hi+1).map(c=>this.getChunk(c)));
            if (token!==this.token) return;
            this.applyRows(blocks,lo,hi);
            this.axis.applyOptions({timeVisible:period!=='1D'});
            this.axis.setVisibleLogicalRange({from:(from-this.first)/this.step,to:(to-this.first)/this.step});
            this.loading=false;
            this.onRange(this.axis.getVisibleLogicalRange());
        } finally {
            if (token===this.token) {this.loading=false;document.querySelector('#load').hidden=true;}
        }
    }
    onRange(range) {
        clearTimeout(this.timer);
        if (this.loading || !range || !this.rows.length) return;
        const [left,right]=this.times(range);
        const startDate=date(Math.max(left,this.manifest.start)).slice(0,10);
        const endDate=date(Math.min(right,this.manifest.end)).slice(0,10);
        document.querySelector('#visibleDates').textContent=`${startDate} — ${endDate}`;
        this.quote(this.lastVisible());
        const chunks=this.manifest.candles[this.period];
        const lo=range.from<120?Math.max(0,this.lo-1):this.lo;
        const hi=range.to>this.rows.length-120?Math.min(chunks.length-1,this.hi+1):this.hi;
        if (lo===this.lo && hi===this.hi) return;
        const token=this.token;
        this.timer=setTimeout(async()=>{
            try {
                const blocks=await Promise.all(chunks.slice(lo,hi+1).map(c=>this.getChunk(c)));
                if (token!==this.token || this.loading || (lo>=this.lo && hi<=this.hi)) return;
                const keep=this.times();
                this.loading=true;
                this.applyRows(blocks,lo,hi);
                this.axis.setVisibleLogicalRange({from:(keep[0]-this.first)/this.step,to:(keep[1]-this.first)/this.step});
                this.loading=false;this.onRange(this.axis.getVisibleLogicalRange());
            } catch(err) {this.loading=false;this.onError(err);}
        },100);
    }
}
