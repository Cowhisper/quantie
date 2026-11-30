#!/usr/bin/env python3
"""
数据可视化页面: 按标签 / 时间 / 股票代码筛选训练样本, 表格 + T 日 K 线检查原始数据

加载模型 checkpoint (--ckpt, 默认 dl/checkpoints/best.pt) 后额外支持:
  - 样本表格展示 预测标签 / 预测涨跌幅, 并可按 预测标签 / 预测对错 (预测-GT) 筛选
  - 分类混淆矩阵 (GT × 预测, 随时间/代码筛选联动), 点击单元格直接筛选该 预测-GT 组合
  - K 线标题展示该样本的预测结果
  全量预测在启动时计算一次并缓存到 <ckpt>.viscache.npz (按 seq_len/样本数/ckpt mtime 校验)
  --ckpt "" 或模型文件不存在时退化为只看原始数据

样本口径与训练一致 (StockDataset 索引, 含异常过滤);
K 线图展示截至信号日的 T 日窗口 + 预测日 (高亮)

用法:
    python dl/vis.py                    # http://127.0.0.1:5002
    python dl/vis.py --port 5003 --seq_len 30 --ckpt dl/checkpoints/best.pt
"""
import argparse
import os
import time

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from torch.utils.data import DataLoader

from data import (CLS_BINS, CLS_NAMES, RET_CLIP, StockDataset, load_names,
                  load_stocks)
from log_util import fmt_eta
from net import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECHARTS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "lib", "web", "vendor"))
N_CLS = len(CLS_NAMES)

app = Flask(__name__)
S = {}  # 启动时加载的全局数据


def build_state(data_dir, seq_len, db_path):
    meta, stocks = load_stocks(data_dir)
    ds = StockDataset(stocks, meta, seq_len)
    si_arr, t_arr = ds.index[:, 0], ds.index[:, 1]
    s_date = np.empty(len(ds), np.int32)
    s_ret = np.empty(len(ds), np.float32)
    for si, ticker in enumerate(ds.tickers):
        lo, hi = np.searchsorted(si_arr, si), np.searchsorted(si_arr, si + 1)
        if lo == hi:
            continue
        _, _, ret, dates, _ = stocks[ticker]
        s_date[lo:hi] = dates[t_arr[lo:hi]]
        s_ret[lo:hi] = ret[t_arr[lo:hi]]
    order = np.argsort(-s_date, kind="stable")  # 预测日倒序, 启动时排一次
    return {"stocks": stocks, "ds": ds, "names": load_names(db_path),
            "s_date": s_date, "s_ret": s_ret, "order": order,
            "ticker2si": {t: i for i, t in enumerate(ds.tickers)},
            "seq_len": seq_len, "has_preds": False}


def run_inference(ckpt_path, batch_size, num_workers, log_interval):
    """对全部样本跑一遍模型, 返回 (pred_cls int8, pred_reg float32), 带磁盘缓存"""
    cache_path = ckpt_path + ".viscache.npz"
    mtime = os.path.getmtime(ckpt_path)
    ds, seq_len = S["ds"], S["seq_len"]
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        if ("probs" in z.files and int(z["seq_len"]) == seq_len
                and int(z["n"]) == len(ds) and float(z["mtime"]) == mtime):
            print(f"预测缓存命中 {cache_path}")
            return z["pred_cls"], z["pred_reg"], z["probs"]

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    model, ckpt = load_model(ckpt_path, device)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    pred_cls = np.empty(len(ds), np.int8)
    pred_reg = np.empty(len(ds), np.float32)
    probs = np.empty((len(ds), N_CLS), np.float16)
    pos, t0, total = 0, time.time(), len(loader)
    print(f"全量预测 {len(ds)} 条 (设备 {device}, epoch {ckpt.get('epoch', '?')}) ...")
    with torch.no_grad():
        for step, batch in enumerate(loader):
            logits, pred = model(batch["x"].to(device),
                                 batch["sector"].to(device))
            b = len(pred)
            pred_cls[pos:pos + b] = (logits.argmax(dim=-1).cpu().numpy()
                                     .astype(np.int8))
            pred_reg[pos:pos + b] = pred.cpu().numpy()
            probs[pos:pos + b] = (torch.softmax(logits, dim=-1).cpu().numpy()
                                  .astype(np.float16))
            pos += b
            done = step + 1
            if log_interval and done % log_interval == 0:
                el = time.time() - t0
                print(f"  预测 [{done}/{total}] | {done / el:.0f} it/s "
                      f"| ETA {fmt_eta(el / done * (total - done))}", flush=True)
    print(f"全量预测完成, 用时 {time.time() - t0:.0f}s")
    np.savez(cache_path, pred_cls=pred_cls, pred_reg=pred_reg, probs=probs,
             seq_len=seq_len, n=len(ds), mtime=mtime)
    return pred_cls, pred_reg, probs


def find_sample_row(ticker, t):
    """按 (ticker, 预测日下标 t) 二分定位样本行号, 不存在返回 None"""
    si = S["ticker2si"].get(ticker)
    if si is None:
        return None
    ds = S["ds"]
    si_arr, t_arr = ds.index[:, 0], ds.index[:, 1]
    lo, hi = np.searchsorted(si_arr, si), np.searchsorted(si_arr, si + 1)
    j = int(np.searchsorted(t_arr[lo:hi], t))
    if lo + j < hi and t_arr[lo + j] == t:
        return lo + j
    return None


def filter_mask(args, with_label_filters=True):
    """时间/代码 (+ 可选的标签/预测/对错) 筛选掩码"""
    ds, s_date = S["ds"], S["s_date"]
    start = int(args.get("start") or 0)
    end = int(args.get("end") or 99999999)
    ticker_q = args.get("ticker", "").strip().lower()
    mask = (s_date >= start) & (s_date <= end)
    if ticker_q:
        si_hit = [i for i, t in enumerate(ds.tickers) if ticker_q in t.lower()]
        mask &= np.isin(ds.index[:, 0], si_hit) if si_hit else False
    if with_label_filters:
        label = int(args.get("label", -1))
        if label >= 0:
            mask &= ds.cls_labels == label
        if S["has_preds"]:
            pred_q = int(args.get("pred", -1))
            correct_q = int(args.get("correct", -1))
            if pred_q >= 0:
                mask &= S["pred_cls"] == pred_q
            if correct_q >= 0:
                mask &= (S["pred_cls"] == ds.cls_labels) == bool(correct_q)
    return mask


@app.route("/")
def index():
    return INDEX_HTML


@app.route("/vendor/echarts.min.js")
def echarts_js():
    return send_from_directory(ECHARTS_DIR, "echarts.min.js")


@app.route("/api/filters")
def api_filters():
    ds = S["ds"]
    return jsonify({
        "labels": CLS_NAMES,
        "total": len(ds),
        "seq_len": S["seq_len"],
        "date_min": int(S["s_date"].min()),
        "date_max": int(S["s_date"].max()),
        "counts": np.bincount(ds.cls_labels, minlength=N_CLS).tolist(),
        "has_preds": S["has_preds"],
        "ckpt": S.get("ckpt", ""),
    })


@app.route("/api/samples")
def api_samples():
    ds = S["ds"]
    page = max(int(request.args.get("page", 1)), 1)
    page_size = min(max(int(request.args.get("page_size", 50)), 1), 200)

    mask = filter_mask(request.args)
    sel = S["order"][mask[S["order"]]]  # 已按预测日倒序
    total = len(sel)
    rows = sel[(page - 1) * page_size: page * page_size]

    items = []
    for r in rows:
        si, t = ds.index[r]
        ticker = ds.tickers[si]
        dates = S["stocks"][ticker][3]
        ret = float(S["s_ret"][r])
        item = {
            "ticker": ticker, "name": S["names"].get(ticker, ticker),
            "signal_date": int(dates[t - 1]), "pred_date": int(S["s_date"][r]),
            "ret": round(ret * 100, 2), "cls": int(ds.cls_labels[r]),
            "cls_name": CLS_NAMES[ds.cls_labels[r]],
        }
        if S["has_preds"]:
            pc = int(S["pred_cls"][r])
            item.update(pred_cls=pc, pred_name=CLS_NAMES[pc],
                        pred_ret=round(float(S["pred_reg"][r]) * RET_CLIP * 100, 2),
                        probs=[round(float(v), 4) for v in S["probs"][r]])
        items.append(item)
    return jsonify({"total": total, "page": page, "page_size": page_size,
                    "rows": items})


@app.route("/api/confusion")
def api_confusion():
    if not S["has_preds"]:
        return jsonify({"error": "未加载模型, 无预测结果"}), 400
    ds = S["ds"]
    mask = filter_mask(request.args, with_label_filters=False)
    sel = np.flatnonzero(mask)
    cm = np.bincount(ds.cls_labels[sel] * N_CLS + S["pred_cls"][sel],
                     minlength=N_CLS * N_CLS).reshape(N_CLS, N_CLS)
    return jsonify({"labels": CLS_NAMES, "matrix": cm.tolist(),
                    "total": int(len(sel))})


@app.route("/api/kline")
def api_kline():
    ticker = request.args.get("ticker", "")
    date = int(request.args.get("date", 0))
    stocks, seq_len = S["stocks"], S["seq_len"]
    if ticker not in stocks:
        return jsonify({"error": "未知股票代码"}), 404
    x, _, ret, dates, _ = stocks[ticker]
    i = int(np.searchsorted(dates, date))
    if i >= len(dates) or int(dates[i]) != date:
        return jsonify({"error": "该日期无行情"}), 404

    lo = max(0, i - seq_len)
    bars = [{"date": str(dates[j]), "open": round(float(x[j, 1]), 3),
             "high": round(float(x[j, 2]), 3), "low": round(float(x[j, 3]), 3),
             "close": round(float(x[j, 4]), 3), "volume": float(x[j, 5]),
             "turn": round(float(x[j, 6]), 3)}
            for j in range(lo, i + 1)]
    resp = {"ticker": ticker, "name": S["names"].get(ticker, ticker),
            "signal_date": str(dates[i - 1]) if i >= 1 else None,
            "pred_date": str(dates[i]), "bars": bars, "seq_len": seq_len}
    if np.isfinite(ret[i]):
        r = float(np.clip(ret[i], -RET_CLIP, RET_CLIP))
        cls = int(np.digitize(r, CLS_BINS))
        resp.update(ret=round(float(ret[i]) * 100, 2), cls=cls,
                    cls_name=CLS_NAMES[cls])
    if S["has_preds"]:
        row = find_sample_row(ticker, i)
        if row is not None:
            pc = int(S["pred_cls"][row])
            resp.update(pred_cls=pc, pred_name=CLS_NAMES[pc],
                        pred_ret=round(float(S["pred_reg"][row]) * RET_CLIP * 100, 2))
    return jsonify(resp)


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>dl 数据检查</title>
<script src="/vendor/echarts.min.js"></script>
<script>if (!window.echarts) document.write('<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"><\\/script>')</script>
<style>
  body { font-family: -apple-system, "PingFang SC", sans-serif; margin: 16px; color: #222; }
  .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
  select, input, button { padding: 5px 8px; font-size: 14px; }
  button { cursor: pointer; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }
  th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
  th { background: #f5f5f5; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #f0f7ff; }
  tbody tr.sel { background: #dcecff; }
  .lbl { padding: 1px 6px; border-radius: 4px; color: #fff; font-size: 12px; }
  #info { color: #666; font-size: 13px; }
  #chart { width: 100%; height: 520px; margin-top: 6px; border: 1px solid #eee; }
  #cm { width: 720px; height: 380px; border: 1px solid #eee; }
  .secTitle { margin: 14px 0 6px; font-weight: 600; }
  .hint { color: #999; font-size: 12px; font-weight: normal; }
  .probbar { display: flex; height: 12px; width: 170px; border-radius: 3px;
             overflow: hidden; background: #eee; margin: 0 auto; }
  .probbar div { height: 100%; }
</style>
</head>
<body>
<div class="bar">
  <b>数据检查</b>
  <label>GT 标签 <select id="label"><option value="-1">全部</option></select></label>
  <label class="predOnly">预测标签 <select id="pred"><option value="-1">全部</option></select></label>
  <label class="predOnly">对错 <select id="correct">
    <option value="-1">全部</option><option value="1">正确</option><option value="0">错误</option>
  </select></label>
  <label>预测日 <input type="date" id="start"> ~ <input type="date" id="end"></label>
  <label>股票代码 <input type="text" id="ticker" placeholder="sh.600519 / 600519" size="14"></label>
  <button id="query">查询</button>
  <span id="info"></span>
</div>

<div id="cmWrap" style="display:none">
  <div class="secTitle">混淆矩阵 (GT × 预测) <span class="hint">随时间/代码筛选联动, 点击单元格筛选该 预测-GT 组合</span></div>
  <div id="cm"></div>
</div>

<div class="secTitle">样本</div>
<table>
  <thead><tr id="headRow"></tr></thead>
  <tbody id="rows"></tbody>
</table>
<div class="bar" style="margin-top:8px">
  <button id="prev">上一页</button>
  <span id="pageInfo"></span>
  <button id="next">下一页</button>
</div>

<div id="chartTitle" class="secTitle"></div>
<div id="chart"></div>

<script>
const LBL_COLORS = ['#1b5e20','#388e3c','#7cb342','#9e9e9e','#ef9a9a','#e53935','#b71c1c'];
const chart = echarts.init(document.getElementById('chart'));
const cmChart = echarts.init(document.getElementById('cm'));
let page = 1, total = 0, pageSize = 50, selRow = null, hasPreds = false, LABELS = [];

const fmtDate = d => String(d).replace(/(\\d{4})(\\d{2})(\\d{2})/, '$1-$2-$3');
const toYmd = s => s ? parseInt(s.replace(/-/g, '')) : 0;
const fmtCnt = c => c >= 10000 ? (c / 10000).toFixed(1) + '万' : c;

async function init() {
  const f = await (await fetch('/api/filters')).json();
  hasPreds = f.has_preds;
  LABELS = f.labels;
  const sel = document.getElementById('label');
  const selP = document.getElementById('pred');
  f.labels.forEach((n, i) => {
    sel.appendChild(new Option(`${n} (${f.counts[i].toLocaleString()})`, i));
    selP.appendChild(new Option(n, i));
  });
  document.getElementById('info').textContent =
    `共 ${f.total.toLocaleString()} 样本 | 窗口 T=${f.seq_len}` +
    (hasPreds ? ` | 模型 ${f.ckpt}` : ' | 未加载模型 (无预测)');
  if (!hasPreds) document.querySelectorAll('.predOnly').forEach(e => e.style.display = 'none');
  const cols = ['股票代码','名称','信号日','预测日','涨跌幅(%)','GT 标签'];
  if (hasPreds) cols.push('预测标签','预测涨跌幅(%)','各类概率','对错');
  document.getElementById('headRow').innerHTML = cols.map(c => `<th>${c}</th>`).join('');
  document.getElementById('cmWrap').style.display = hasPreds ? '' : 'none';
  query(1);
}

function curParams() {
  return new URLSearchParams({
    label: document.getElementById('label').value,
    pred: document.getElementById('pred').value,
    correct: document.getElementById('correct').value,
    start: toYmd(document.getElementById('start').value),
    end: toYmd(document.getElementById('end').value),
    ticker: document.getElementById('ticker').value.trim(),
  });
}

async function query(p) {
  page = p;
  const params = curParams();
  params.set('page', page); params.set('page_size', pageSize);
  const d = await (await fetch('/api/samples?' + params)).json();
  total = d.total;
  const tb = document.getElementById('rows');
  tb.innerHTML = '';
  d.rows.forEach(r => {
    const tr = document.createElement('tr');
    let html = `<td>${r.ticker}</td><td>${r.name}</td>
      <td>${fmtDate(r.signal_date)}</td><td>${fmtDate(r.pred_date)}</td>
      <td style="color:${r.ret >= 0 ? '#e53935' : '#26a69a'}">${r.ret.toFixed(2)}</td>
      <td><span class="lbl" style="background:${LBL_COLORS[r.cls]}">${r.cls_name}</span></td>`;
    if (hasPreds) {
      const ok = r.pred_cls === r.cls;
      html += `<td><span class="lbl" style="background:${LBL_COLORS[r.pred_cls]}">${r.pred_name}</span></td>
        <td style="color:${r.pred_ret >= 0 ? '#e53935' : '#26a69a'}">${r.pred_ret.toFixed(2)}</td>
        <td><div class="probbar">${r.probs.map((pv, i) =>
          `<div style="width:${(pv * 100).toFixed(1)}%;background:${LBL_COLORS[i]}" ` +
          `title="${LABELS[i]} ${(pv * 100).toFixed(1)}%"></div>`).join('')}</div></td>
        <td style="color:${ok ? '#388e3c' : '#e53935'};font-weight:600">${ok ? '✓' : '✗'}</td>`;
    }
    tr.innerHTML = html;
    tr.onclick = () => {
      if (selRow) selRow.classList.remove('sel');
      selRow = tr; tr.classList.add('sel');
      loadKline(r.ticker, r.pred_date);
    };
    tb.appendChild(tr);
  });
  document.getElementById('pageInfo').textContent =
    `第 ${page} 页 / 共 ${total.toLocaleString()} 条`;
  if (hasPreds) loadConfusion();
}

async function loadConfusion() {
  const params = curParams();  // 后端忽略标签/预测/对错, 只按时间/代码统计
  const d = await (await fetch('/api/confusion?' + params)).json();
  if (d.error) return;
  const n = d.labels.length;
  let maxV = 0;
  const data = [];
  d.matrix.forEach((row, gt) => {
    const rowTotal = row.reduce((a, b) => a + b, 0);
    row.forEach((c, pr) => {
      maxV = Math.max(maxV, c);
      data.push({ value: [pr, gt, Math.log10(c + 1)], count: c, rowTotal });
    });
  });
  cmChart.setOption({
    animation: false,
    tooltip: { formatter: p =>
      `GT ${d.labels[p.value[1]]} → 预测 ${d.labels[p.value[0]]}<br/>` +
      `${p.data.count.toLocaleString()} 条 (${(100 * p.data.count / p.data.rowTotal).toFixed(1)}% of GT行)` },
    grid: { left: 90, right: 20, top: 30, bottom: 70 },
    xAxis: { type: 'category', data: d.labels, name: '预测', nameLocation: 'middle', nameGap: 30 },
    yAxis: { type: 'category', data: d.labels, name: 'GT', inverse: true },
    visualMap: { min: 0, max: Math.log10(maxV + 1), calculable: true, orient: 'horizontal',
                 left: 'center', bottom: 0, text: ['多', '少'],
                 inRange: { color: ['#f5f5f5', '#90caf9', '#1565c0'] } },
    series: [{ type: 'heatmap', data,
               label: { show: true, fontSize: 10, formatter: p => fmtCnt(p.data.count) },
               emphasis: { itemStyle: { shadowBlur: 8, shadowColor: 'rgba(0,0,0,0.4)' } } }],
  }, true);
  cmChart.off('click');
  cmChart.on('click', p => {
    document.getElementById('pred').value = p.value[0];
    document.getElementById('label').value = p.value[1];
    query(1);
  });
}

async function loadKline(ticker, date) {
  const d = await (await fetch(`/api/kline?ticker=${ticker}&date=${date}`)).json();
  if (d.error) { alert(d.error); return; }
  const dates = d.bars.map(b => fmtDate(b.date));
  const kdata = d.bars.map((b, i) => {
    const item = { value: [b.open, b.close, b.low, b.high] };
    if (i === d.bars.length - 1)
      item.itemStyle = { color: '#90caf9', borderColor: '#1565c0' };  // 预测日高亮
    return item;
  });
  const vdata = d.bars.map(b => ({
    value: b.volume,
    itemStyle: { color: b.close >= b.open ? '#ef5350' : '#26a69a' },
  }));
  document.getElementById('chartTitle').textContent =
    `${d.ticker} ${d.name} | 信号日 ${fmtDate(d.signal_date)} → 预测日 ${fmtDate(d.pred_date)}` +
    (d.cls_name ? ` | GT ${d.cls_name} ${d.ret}%` : '') +
    (d.pred_name ? ` | 预测 ${d.pred_name} ${d.pred_ret}%` : '');
  chart.setOption({
    animation: false,
    tooltip: { trigger: 'axis', axisPointer: { type: 'cross' } },
    grid: [{ left: 60, right: 20, height: '58%' },
           { left: 60, right: 20, top: '72%', height: '18%' }],
    xAxis: [{ type: 'category', data: dates, gridIndex: 0 },
            { type: 'category', data: dates, gridIndex: 1, show: false }],
    yAxis: [{ scale: true, gridIndex: 0 }, { gridIndex: 1, show: false }],
    dataZoom: [{ type: 'inside', xAxisIndex: [0, 1] }],
    series: [
      { name: 'K线', type: 'candlestick', data: kdata,
        itemStyle: { color: '#ef5350', color0: '#26a69a',
                     borderColor: '#ef5350', borderColor0: '#26a69a' },
        markPoint: { symbolSize: 44, label: { fontSize: 11 }, data: [
          { coord: [d.bars.length - 2, d.bars[d.bars.length - 2].high],
            value: '信号', itemStyle: { color: '#ff9800' } },
          { coord: [d.bars.length - 1, d.bars[d.bars.length - 1].high],
            value: '预测', itemStyle: { color: '#1565c0' } },
        ] } },
      { name: '成交量', type: 'bar', data: vdata, xAxisIndex: 1, yAxisIndex: 1 },
    ],
  }, true);
}

document.getElementById('query').onclick = () => query(1);
document.getElementById('prev').onclick = () => page > 1 && query(page - 1);
document.getElementById('next').onclick = () =>
  page * pageSize < total && query(page + 1);
init();
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description="dl 训练数据/预测结果可视化检查页面")
    p.add_argument("--data_dir", default="dl/data")
    p.add_argument("--db", default="a_stock_daily.db", help="查股票名称用")
    p.add_argument("--ckpt", default="dl/checkpoints/best.pt",
                   help="模型 checkpoint, 用于预测结果/混淆矩阵; 空字符串关闭")
    p.add_argument("--seq_len", type=int, default=30, help="K 线窗口长度 T")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_interval", type=int, default=200,
                   help="全量预测时每 N 个 batch 打印进度, 0 关闭")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5002)
    args = p.parse_args()

    print(f"加载数据 {args.data_dir} (T={args.seq_len}) ...")
    S.update(build_state(args.data_dir, args.seq_len, args.db))
    print(f"样本 {len(S['ds'])} 条 | 股票 {len(S['ds'].tickers)} 只 | "
          f"预测日 {S['s_date'].min()} ~ {S['s_date'].max()}")

    if args.ckpt and os.path.exists(args.ckpt):
        S["ckpt"] = args.ckpt
        S["pred_cls"], S["pred_reg"], S["probs"] = run_inference(
            args.ckpt, args.batch_size, args.num_workers, args.log_interval)
        S["has_preds"] = True
    else:
        print(f"模型 {args.ckpt or '(未指定)'} 不存在, 只看原始数据")

    print(f"打开 http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
