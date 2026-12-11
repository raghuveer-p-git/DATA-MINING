/**
 * LexiMine Animated SVG Charting Library (Zero external dependencies)
 */

(function (global) {
    "use strict";

    const COLORS = {
        positive: "#2fb873",
        neutral: "#329eaa",
        negative: "#e95146",
        indigo: "#2d7280",
        cyan: "#329eaa"
    };

    function escapeHtml(s) {
        return String(s).replace(/[&<>"']/g, m => ({
            "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
        }[m]));
    }

    function renderClassDonut(container, records) {
        const counts = { positive: 0, neutral: 0, negative: 0 };
        for (const r of records) {
            const s = String(r.sentiment || "").toLowerCase().trim();
            if (counts[s] !== undefined) counts[s]++;
        }
        const total = records.length || 1;
        const r = 64;
        const circ = 2 * Math.PI * r;

        const segments = [
            { key: "positive", label: "Positive", color: COLORS.positive, val: counts.positive },
            { key: "neutral", label: "Neutral", color: COLORS.neutral, val: counts.neutral },
            { key: "negative", label: "Negative", color: COLORS.negative, val: counts.negative }
        ];

        let offset = 0;
        const circlesHtml = segments.map(seg => {
            const frac = seg.val / total;
            const dash = frac * circ;
            const el = `<circle cx="90" cy="90" r="${r}" fill="none" stroke="${seg.color}" stroke-width="22"
                stroke-dasharray="${dash.toFixed(2)} ${(circ - dash).toFixed(2)}"
                stroke-dashoffset="${(-offset).toFixed(2)}"
                transform="rotate(-90 90 90)"
                style="transition: stroke-dasharray 0.9s cubic-bezier(0.22,1,0.36,1);" />`;
            offset += dash;
            return el;
        }).join("");

        const legendHtml = segments.map(seg => {
            const pct = ((seg.val / total) * 100).toFixed(1);
            return `
                <div style="display:flex; align-items:center; justify-content:space-between; padding:8px 10px; border-radius:10px; background:#f8faf9; border:1px solid #e7ece9;">
                    <div style="display:flex; align-items:center; gap:9px;">
                        <span style="width:10px; height:10px; border-radius:3px; background:${seg.color}; display:inline-block;"></span>
                        <span style="font-weight:600; font-size:13px;">${seg.label}</span>
                    </div>
                    <div style="font-family:var(--font-mono); font-size:12.5px;">
                        <strong>${seg.val}</strong> <span style="color:var(--text-muted);">(${pct}%)</span>
                    </div>
                </div>
            `;
        }).join("");

        container.innerHTML = `
            <div style="display:flex; align-items:center; gap:20px; flex-wrap:wrap; justify-content:center;">
                <svg width="180" height="180" viewBox="0 0 180 180" style="flex-shrink:0;">
                    <circle cx="90" cy="90" r="${r}" fill="none" stroke="#edf1ef" stroke-width="22" />
                    ${circlesHtml}
                    <text x="90" y="86" text-anchor="middle" fill="#1f2d26" font-size="22" font-weight="800" font-family="var(--font-mono)">${total}</text>
                    <text x="90" y="105" text-anchor="middle" fill="#89968f" font-size="11" font-weight="600">REVIEWS</text>
                </svg>
                <div style="flex:1; min-width:190px; display:flex; flex-direction:column; gap:8px;">
                    ${legendHtml}
                </div>
            </div>
        `;
    }

    function renderCategoryStackedBars(container, records) {
        const map = new Map();
        for (const r of records) {
            const cat = r.product_category || "General";
            if (!map.has(cat)) map.set(cat, { positive: 0, neutral: 0, negative: 0, total: 0 });
            const row = map.get(cat);
            const s = String(r.sentiment || "").toLowerCase().trim();
            if (row[s] !== undefined) row[s]++;
            row.total++;
        }

        const rows = Array.from(map.entries()).sort((a, b) => b[1].total - a[1].total);
        const cardsHtml = rows.map(([cat, d]) => {
            const t = d.total || 1;
            const pPos = (d.positive / t) * 100;
            const pNeu = (d.neutral / t) * 100;
            const pNeg = (d.negative / t) * 100;
            return `
                <article class="category-score-card">
                    <div class="category-score-head">
                        <strong>${escapeHtml(cat)}</strong>
                        <span>${d.total} reviews</span>
                    </div>
                    <div class="category-stack-bar" role="img" aria-label="${escapeHtml(cat)} sentiment distribution">
                        <span style="width:${pPos.toFixed(1)}%; background:${COLORS.positive};" title="Positive: ${d.positive}"></span>
                        <span style="width:${pNeu.toFixed(1)}%; background:${COLORS.neutral};" title="Neutral: ${d.neutral}"></span>
                        <span style="width:${pNeg.toFixed(1)}%; background:${COLORS.negative};" title="Negative: ${d.negative}"></span>
                    </div>
                    <div class="category-score-stats">
                        <span><i class="sentiment-dot pos"></i>${Math.round(pPos)}% positive</span>
                        <span><i class="sentiment-dot neu"></i>${Math.round(pNeu)}% neutral</span>
                        <span><i class="sentiment-dot neg"></i>${Math.round(pNeg)}% negative</span>
                    </div>
                </article>
            `;
        }).join("");

        container.innerHTML = `
            <div class="category-score-grid">${cardsHtml}</div>
        `;
    }

    function renderMonthlyTrend(container, records) {
        const monthMap = new Map();
        for (const r of records) {
            const m = String(r.review_date || "2026-01").slice(0, 7);
            if (!monthMap.has(m)) monthMap.set(m, { positive: 0, neutral: 0, negative: 0 });
            const s = String(r.sentiment || "").toLowerCase().trim();
            if (monthMap.get(m)[s] !== undefined) monthMap.get(m)[s]++;
        }

        const months = Array.from(monthMap.keys()).sort();
        if (months.length < 2) {
            container.innerHTML = `<div style="color:var(--text-muted); padding:20px;">Not enough date points to render temporal trend.</div>`;
            return;
        }

        const W = 600, H = 230, padL = 38, padR = 14, padT = 14, padB = 32;
        const innerW = W - padL - padR;
        const innerH = H - padT - padB;

        let maxVal = 5;
        for (const m of months) {
            const d = monthMap.get(m);
            maxVal = Math.max(maxVal, d.positive + d.neutral + d.negative);
        }
        maxVal = Math.ceil(maxVal / 5) * 5;

        const slotWidth = innerW / months.length;
        const barWidth = Math.min(30, slotWidth * 0.62);

        const gridLines = [0, 0.25, 0.5, 0.75, 1].map(f => {
            const y = padT + innerH * (1 - f);
            const val = Math.round(maxVal * f);
            return `
                <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e8eeeb" />
                <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#89968f" font-size="10" font-family="var(--font-mono)">${val}</text>
            `;
        }).join("");

        const xLabels = months.map((m, i) => {
            if (months.length > 8 && i % 2 !== 0 && i !== months.length - 1) return "";
            const x = padL + i * slotWidth + slotWidth / 2;
            return `<text x="${x}" y="${H - 8}" text-anchor="middle" fill="#66746c" font-size="10" font-family="var(--font-mono)">${m.slice(5)}</text>`;
        }).join("");

        const bars = months.map((m, i) => {
            const d = monthMap.get(m);
            const x = padL + i * slotWidth + (slotWidth - barWidth) / 2;
            let y = padT + innerH;
            const parts = [
                { label: "Positive", key: "positive", color: COLORS.positive },
                { label: "Neutral", key: "neutral", color: COLORS.neutral },
                { label: "Negative", key: "negative", color: COLORS.negative }
            ].map((segment, index) => {
                const h = (d[segment.key] / maxVal) * innerH;
                y -= h;
                return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${h.toFixed(1)}" rx="${index === 2 ? 3 : 1}" fill="${segment.color}" />`;
            }).join("");
            return `<g>${parts}<title>${m}: ${d.positive} positive, ${d.neutral} neutral, ${d.negative} negative</title></g>`;
        }).join("");

        container.innerHTML = `
            <svg class="svg-chart" viewBox="0 0 ${W} ${H}">
                ${gridLines}
                ${xLabels}
                ${bars}
            </svg>
            <div style="display:flex; gap:16px; font-size:11.5px; color:var(--text-secondary); margin-top:4px;">
                <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${COLORS.positive};margin-right:6px;vertical-align:middle;"></span>Positive</span>
                <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${COLORS.neutral};margin-right:6px;vertical-align:middle;"></span>Neutral</span>
                <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${COLORS.negative};margin-right:6px;vertical-align:middle;"></span>Negative</span>
            </div>
        `;
    }

    function renderRatingMatrix(container, records) {
        const ratings = [5, 4, 3, 2, 1];
        const matrix = {};
        ratings.forEach(r => matrix[r] = { positive: 0, neutral: 0, negative: 0, total: 0 });

        for (const rec of records) {
            const rt = Math.min(5, Math.max(1, parseInt(rec.rating, 10) || 3));
            const s = String(rec.sentiment || "").toLowerCase().trim();
            if (matrix[rt] && matrix[rt][s] !== undefined) {
                matrix[rt][s]++;
                matrix[rt].total++;
            }
        }

        const rowsHtml = ratings.map(rt => {
            const d = matrix[rt];
            const cellStyle = (val, rgb) => {
                const alpha = d.total > 0 ? Math.min(0.45, (val / Math.max(1, records.length * 0.22)) * 0.42 + (val > 0 ? 0.06 : 0)) : 0;
                return `background: rgba(${rgb}, ${alpha.toFixed(2)}); font-family:var(--font-mono); font-weight:${val > 0 ? 700 : 400}; color:#1f2d26; text-align:center;`;
            };
            return `
                <tr>
                    <td style="font-family:var(--font-mono); font-weight:700; color:#c59b2d;">${"★".repeat(rt)} <span style="color:var(--text-muted); font-size:11px;">(${rt})</span></td>
                    <td style="${cellStyle(d.positive, "47,184,115")}">${d.positive}</td>
                    <td style="${cellStyle(d.neutral, "50,158,170")}">${d.neutral}</td>
                    <td style="${cellStyle(d.negative, "233,81,70")}">${d.negative}</td>
                    <td style="font-family:var(--font-mono); text-align:right; color:var(--text-secondary);">${d.total}</td>
                </tr>
            `;
        }).join("");

        container.innerHTML = `
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Star Rating</th>
                            <th style="text-align:center;">Positive</th>
                            <th style="text-align:center;">Neutral</th>
                            <th style="text-align:center;">Negative</th>
                            <th style="text-align:right;">Total</th>
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>
            </div>
        `;
    }

    function renderConfidenceRing(container, confidence, cls) {
        const color = COLORS[cls] || COLORS.indigo;
        const pct = Math.round(confidence * 100);
        const r = 38;
        const circ = 2 * Math.PI * r;
        const dash = confidence * circ;

        container.innerHTML = `
            <svg width="94" height="94" viewBox="0 0 94 94">
                <circle cx="47" cy="47" r="${r}" fill="none" stroke="#edf1ef" stroke-width="8" />
                <circle cx="47" cy="47" r="${r}" fill="none" stroke="${color}" stroke-width="8" stroke-linecap="round"
                    stroke-dasharray="${dash.toFixed(1)} ${(circ - dash).toFixed(1)}"
                    transform="rotate(-90 47 47)"
                    style="transition: stroke-dasharray 0.7s cubic-bezier(0.22,1,0.36,1);" />
                <text x="47" y="45" text-anchor="middle" fill="#1f2d26" font-size="18" font-weight="800" font-family="var(--font-mono)">${pct}%</text>
                <text x="47" y="60" text-anchor="middle" fill="#89968f" font-size="9.5" font-weight="600">CONF.</text>
            </svg>
        `;
    }

    function renderModelComparisonChart(container, modelList) {
        const rowsHtml = modelList.map(m => {
            const acc = (m.metrics.accuracy * 100).toFixed(1);
            const f1 = (m.metrics.macroF1 * 100).toFixed(1);
            return `
                <div style="margin-bottom:15px;">
                    <div style="display:flex; justify-content:space-between; font-size:13px; margin-bottom:6px;">
                        <span style="font-weight:700;">${escapeHtml(m.name)}</span>
                        <span style="font-family:var(--font-mono); font-size:12px; color:var(--text-secondary);">
                            Acc: <strong style="color:#218957;">${acc}%</strong> · Macro F1: <strong style="color:#247d87;">${f1}%</strong>
                        </span>
                    </div>
                    <div style="display:flex; flex-direction:column; gap:5px;">
                        <div class="bar-track" style="height:8px;">
                            <div class="bar-fill" style="width:${acc}%; background:linear-gradient(90deg, #259e66, #39c27d);"></div>
                        </div>
                        <div class="bar-track" style="height:8px;">
                            <div class="bar-fill" style="width:${f1}%; background:linear-gradient(90deg, #2c8e9a, #56b5bf);"></div>
                        </div>
                    </div>
                </div>
            `;
        }).join("");

        container.innerHTML = `
            <div>${rowsHtml}</div>
            <div style="display:flex; gap:16px; font-size:11.5px; color:var(--text-secondary); margin-top:6px;">
                <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:#2fb873;margin-right:6px;"></span>Test Accuracy (%)</span>
                <span><span style="display:inline-block;width:10px;height:10px;border-radius:2px;background:#329eaa;margin-right:6px;"></span>Macro F1-Score (%)</span>
            </div>
        `;
    }

    global.LexiCharts = {
        renderClassDonut,
        renderCategoryStackedBars,
        renderMonthlyTrend,
        renderRatingMatrix,
        renderConfidenceRing,
        renderModelComparisonChart
    };
})(window);
