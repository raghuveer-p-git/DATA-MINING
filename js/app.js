/**
 * LexiMine Studio — Application Controller & UI Orchestrator
 */

(function () {
    "use strict";

    const CLASSES = window.LexiModels.CLASSES;
    const CLASS_META = {
        positive: { label: "Positive", pill: "pill-pos", color: "#2fb873" },
        neutral: { label: "Neutral", pill: "pill-neu", color: "#329eaa" },
        negative: { label: "Negative", pill: "pill-neg", color: "#e95146" }
    };

    const TAB_META = {
        overview: ["Overview & Analytics", "Customer Review Sentiment Overview"],
        analyzer: ["Live Sentiment Analyzer", "Real-Time Text Classification, Token Attribution & NLP Trace"],
        preprocessing: ["Preprocessing & Feature Lab", "Interactive Ablation Controls, Vocabulary & TF-IDF Explorer"],
        models: ["Model Arena & Evaluation", "Multi-Classifier Leaderboard, Confusion Matrix & 5-Fold CV"],
        dataset: ["Dataset Explorer", "Browse Reviews, Misclassifications & Upload Custom CSV"],
    };

    const state = {
        rawRecords: [],
        experiment: null,
        prevBestAcc: null,
        prevBestF1: null,
        selectedCmModel: "logreg",
        selectedAnalyzerModel: window.PRETRAINED_SENTIMENT_MODEL ? "pretrained" : "logreg",
        cvResults: null,
        dsPage: 1,
        dsPageSize: 15
    };

    function $(id) { return document.getElementById(id); }

    function escapeHtml(s) {
        return String(s == null ? "" : s).replace(/[&<>"']/g, m => ({
            "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
        }[m]));
    }

    function showToast(msg) {
        const toast = $("toast");
        $("toast-msg").textContent = msg;
        toast.classList.add("show");
        clearTimeout(showToast._t);
        showToast._t = setTimeout(() => toast.classList.remove("show"), 3200);
    }

    function animateNumber(el, target, suffix = "", decimals = 1, duration = 650) {
        if (!el) return;
        const start = performance.now();
        const from = 0;
        let done = false;
        function finish() {
            if (done) return;
            done = true;
            el.textContent = target.toFixed(decimals) + suffix;
        }
        function tick(now) {
            if (done) return;
            const p = Math.min(1, (now - start) / duration);
            const eased = 1 - Math.pow(1 - p, 3);
            const val = from + (target - from) * eased;
            el.textContent = val.toFixed(decimals) + suffix;
            if (p < 1) requestAnimationFrame(tick);
            else finish();
        }
        requestAnimationFrame(tick);
        setTimeout(finish, duration + 80);
    }

    function getPipelineOptionsFromUI() {
        return {
            testRatio: parseFloat($("cfg-split").value) || 0.2,
            nbAlpha: parseFloat($("cfg-alpha").value) || 1.0,
            seed: 42,
            prepConfig: {
                removeStopwords: $("cfg-stopwords").checked,
                useStemming: $("cfg-stemming").checked,
                useNegation: $("cfg-negation").checked,
                useBigrams: $("cfg-bigrams").checked,
                sublinearTf: $("cfg-sublinear").checked,
                minDf: parseInt($("cfg-mindf").value, 10) || 2,
                maxFeatures: 2500
            }
        };
    }

    function switchTab(tabId) {
        document.querySelectorAll(".nav-btn").forEach(b => {
            b.classList.toggle("active", b.dataset.tab === tabId);
        });
        document.querySelectorAll(".tab-panel").forEach(p => {
            p.classList.toggle("active", p.id === `tab-${tabId}`);
        });
        const meta = TAB_META[tabId] || ["LexiMine Studio", ""];
        $("topbar-title").textContent = meta[0];
        $("topbar-subtitle").textContent = meta[1];
        $("sidebar").classList.remove("open");
        if (tabId === "analyzer" && state.experiment) renderAnalyzer();
    }

    function runMiningPipeline(showDelta = false) {
        const opts = getPipelineOptionsFromUI();
        const exp = window.LexiModels.runFullExperiment(state.rawRecords, opts);

        if (showDelta && state.prevBestAcc !== null) {
            const dAcc = ((exp.bestModel.metrics.accuracy - state.prevBestAcc) * 100);
            const sign = dAcc >= 0 ? "+" : "";
            const color = dAcc >= 0 ? "#2fb873" : "#e95146";
            $("lab-delta-info").innerHTML = `Best Accuracy: <strong style="color:${color}; font-family:var(--font-mono);">${(exp.bestModel.metrics.accuracy * 100).toFixed(1)}% (${sign}${dAcc.toFixed(2)}%)</strong> · Vocab: <strong>${exp.vocabSize}</strong>`;
        }

        state.prevBestAcc = exp.bestModel.metrics.accuracy;
        state.prevBestF1 = exp.bestModel.metrics.macroF1;
        state.experiment = exp;
        state.cvResults = null;
        $("cv-results-box").style.display = "none";

        // Default analyzer & CM model to current best if first load
        if (!$("cm-model-select").dataset.userChanged) {
            state.selectedCmModel = exp.bestModel.id;
            $("cm-model-select").value = exp.bestModel.id;
        }
        if (!$("analyzer-model-select").dataset.userChanged) {
            state.selectedAnalyzerModel = window.PRETRAINED_SENTIMENT_MODEL ? "pretrained" : exp.bestModel.id;
            $("analyzer-model-select").value = state.selectedAnalyzerModel;
        }

        renderAllViews();
    }

    function renderAllViews() {
        const exp = state.experiment;
        if (!exp) return;

        // Sidebar status
        $("badge-row-count").textContent = state.rawRecords.length;
        $("sidebar-engine-status").textContent = "Models Ready";
        $("sidebar-engine-meta").innerHTML = `Best: ${escapeHtml(exp.bestModel.shortName)} (${(exp.bestModel.metrics.accuracy * 100).toFixed(1)}%)<br/>Vocab: ${exp.vocabSize} features · ${exp.totalTimeMs.toFixed(0)}ms`;

        renderOverview();
        renderAnalyzer();
        renderPreprocessingLab();
        renderModelArena();
        populateDatasetCategories();
        renderDatasetTable();
    }

    // -------------------------------------------------------------------------
    // TAB 1: OVERVIEW
    // -------------------------------------------------------------------------
    function renderOverview() {
        const exp = state.experiment;
        const best = exp.bestModel;

        animateNumber($("kpi-best-acc"), best.metrics.accuracy * 100, "%", 1);
        $("kpi-best-acc-sub").innerHTML = `<span class="pill pill-pos">${escapeHtml(best.shortName)}</span>`;

        animateNumber($("kpi-best-f1"), best.metrics.macroF1 * 100, "%", 1);
        $("kpi-best-f1-sub").textContent = `Weighted F1: ${(best.metrics.weightedF1 * 100).toFixed(1)}%`;

        animateNumber($("kpi-corpus-count"), state.rawRecords.length, "", 0);
        $("kpi-corpus-sub").textContent = `${exp.trainCount} train / ${exp.testCount} test (${Math.round((1 - exp.testRatio) * 100)}/${Math.round(exp.testRatio * 100)})`;

        animateNumber($("kpi-vocab-size"), exp.vocabSize, "", 0);
        $("kpi-vocab-sub").textContent = exp.prepConfig.useBigrams ? "Unigrams + Bigrams (TF-IDF)" : "Unigrams Only (TF-IDF)";

        window.LexiCharts.renderCategoryStackedBars($("chart-category-sentiment"), state.rawRecords);
        window.LexiCharts.renderClassDonut($("chart-class-donut"), state.rawRecords);
        window.LexiCharts.renderMonthlyTrend($("chart-monthly-trend"), state.rawRecords);
        window.LexiCharts.renderRatingMatrix($("chart-rating-sentiment"), state.rawRecords);

        const recentRecords = state.rawRecords
            .slice()
            .sort((a, b) => String(b.review_date || "").localeCompare(String(a.review_date || "")))
            .slice(0, 5);
        $("overview-recent-body").innerHTML = recentRecords.map(record => {
            const sentiment = String(record.sentiment || "").toLowerCase().trim();
            const meta = CLASS_META[sentiment] || { label: "Unknown", pill: "pill-indigo" };
            return `
                <tr>
                    <td class="recent-product-cell">
                        <strong>${escapeHtml(record.product_name || "Customer review")}</strong>
                        <span>${escapeHtml(record.product_category || "General")}</span>
                    </td>
                    <td class="recent-review-cell">${escapeHtml(record.review_text || "")}</td>
                    <td><span class="pill ${meta.pill}">${meta.label}</span></td>
                </tr>
            `;
        }).join("");
    }

    // -------------------------------------------------------------------------
    // TAB 2: LIVE ANALYZER
    // -------------------------------------------------------------------------
    function explainPretrainedPrediction(rawText) {
        const model = window.PRETRAINED_SENTIMENT_MODEL;
        const inspected = window.LexiPreprocessor.preprocessInspect(rawText, model.preprocessing);
        const termCounts = new Map();
        for (const term of inspected.ngrams) {
            if (!Object.prototype.hasOwnProperty.call(model.vocabulary, term)) continue;
            const idx = model.vocabulary[term];
            termCounts.set(idx, (termCounts.get(idx) || 0) + 1);
        }

        const items = [];
        let normSq = 0;
        for (const [idx, rawTf] of termCounts) {
            const tf = 1 + Math.log(rawTf);
            const rawWeight = tf * model.idf[idx];
            items.push({ idx, term: model.terms[idx], rawTf, idf: model.idf[idx], rawWeight, tfidf: rawWeight });
            normSq += rawWeight * rawWeight;
        }
        const norm = Math.sqrt(normSq);
        let score = model.intercept;
        for (const item of items) {
            item.tfidf = norm > 0 ? item.rawWeight / norm : 0;
            item.netPush = model.weights[item.idx] * item.tfidf;
            item.polarityScore = item.netPush;
            score += item.netPush;
        }
        items.sort((a, b) => b.tfidf - a.tfidf);
        const positiveProbability = score >= 0
            ? 1 / (1 + Math.exp(-score))
            : Math.exp(score) / (1 + Math.exp(score));
        const predictedClass = positiveProbability >= 0.5 ? "positive" : "negative";

        const tokenContributions = items.map(item => ({
            term: item.term,
            tfidf: item.tfidf,
            rawTf: item.rawTf,
            idf: item.idf,
            netPush: item.netPush,
            polarityScore: item.polarityScore,
            classScores: {
                positive: item.netPush,
                neutral: 0,
                negative: -item.netPush
            }
        })).sort((a, b) => Math.abs(b.netPush) - Math.abs(a.netPush));

        return {
            predictedClass,
            confidence: Math.max(positiveProbability, 1 - positiveProbability),
            probs: { positive: positiveProbability, neutral: 0, negative: 1 - positiveProbability },
            inspected,
            tfidfItems: items,
            tokenContributions
        };
    }

    function renderAnalyzer() {
        const exp = state.experiment;
        const text = $("analyzer-input").value || "";
        const usingPretrained = state.selectedAnalyzerModel === "pretrained" && Boolean(window.PRETRAINED_SENTIMENT_MODEL);
        const modelEntry = usingPretrained ? null : (exp.models[state.selectedAnalyzerModel] || exp.bestModel);
        const result = usingPretrained
            ? explainPretrainedPrediction(text)
            : window.LexiModels.explainPrediction(modelEntry.classifier, exp.vectorizer, text);

        $("analyzer-model-label").textContent = usingPretrained
            ? "Active model: CSV-trained Logistic Regression (positive / negative)"
            : `Active model: ${modelEntry.name}`;
        $("prob-neu-row").style.display = usingPretrained ? "none" : "";
        $("analyzer-classifier-note").textContent = usingPretrained
            ? "This CSV model was trained on positive/negative labels only; it has no neutral training examples."
            : "The verdict is one predicted label. Mixed reviews with balanced pros and cons are classified as Neutral.";
        const pill = $("analyzer-verdict-pill");
        const meta = CLASS_META[result.predictedClass];
        pill.className = `pill ${meta.pill}`;
        pill.textContent = meta.label.toUpperCase();

        window.LexiCharts.renderConfidenceRing($("analyzer-confidence-ring"), result.confidence, result.predictedClass);

        const pPos = (result.probs.positive * 100).toFixed(1);
        const pNeu = (result.probs.neutral * 100).toFixed(1);
        const pNeg = (result.probs.negative * 100).toFixed(1);
        $("prob-pos-txt").textContent = `${pPos}%`;
        $("prob-neu-txt").textContent = `${pNeu}%`;
        $("prob-neg-txt").textContent = `${pNeg}%`;
        $("prob-pos-bar").style.width = `${pPos}%`;
        $("prob-neu-bar").style.width = `${pNeu}%`;
        $("prob-neg-bar").style.width = `${pNeg}%`;

        // Token contributions
        const contribEl = $("analyzer-contrib-list");
        if (result.tokenContributions.length === 0) {
            contribEl.innerHTML = `<span style="color:var(--text-muted); font-size:12.5px;">No vocabulary terms matched yet — try entering descriptive product feedback.</span>`;
        } else {
            contribEl.innerHTML = result.tokenContributions.slice(0, 12).map(tc => {
                // Color by polarity lean or predicted class push
                let cls = "pill-indigo";
                if (tc.polarityScore > 0.04) cls = "pill-pos";
                else if (tc.polarityScore < -0.04) cls = "pill-neg";
                else cls = "pill-neu";
                const sign = tc.netPush >= 0 ? "+" : "";
                return `<span class="contrib-pill ${cls}" title="TF-IDF: ${tc.tfidf.toFixed(3)}">
                    <span>${escapeHtml(tc.term)}</span>
                    <span style="opacity:0.78; font-size:10.5px;">${sign}${tc.netPush.toFixed(2)}</span>
                </span>`;
            }).join("");
        }

        // 6-Stage Preprocessing Trace
        const ins = result.inspected;
        const stages = [
            { num: "01 · Raw Input", body: escapeHtml(ins.raw || "—") },
            { num: "02 · Cleaned & Lowercased", body: escapeHtml(ins.cleaned || "—") },
            { num: "03 · Contractions Expanded", body: escapeHtml(ins.expanded || "—") },
            {
                num: "04 · Stopwords Filtered",
                body: ins.noStopwords.map(t => `<span class="tok-chip">${escapeHtml(t)}</span>`).join("") || "—"
            },
            {
                num: "05 · Stemmed + Negation Scope",
                body: ins.stemmed.map(t => `<span class="tok-chip ${t.startsWith("NOT_") ? "tok-negated" : ""}">${escapeHtml(t)}</span>`).join("") || "—"
            },
            {
                num: "06 · Final TF-IDF N-grams",
                body: result.tfidfItems.slice(0, 14).map(it =>
                    `<span class="tok-chip ${it.term.includes(" ") ? "tok-bigram" : ""}">${escapeHtml(it.term)} <strong>${it.tfidf.toFixed(2)}</strong></span>`
                ).join("") || `<span style="color:var(--text-muted);">No matched vocab features</span>`
            }
        ];

        $("analyzer-pipeline-stages").innerHTML = stages.map(st => `
            <div class="stage-box">
                <div class="stage-num">${st.num}</div>
                <div class="stage-content">${st.body}</div>
            </div>
        `).join("");

        $("analyzer-token-count").textContent = `${ins.tokens.length} raw tokens → ${ins.stemmed.length} stemmed → ${result.tfidfItems.length} active TF-IDF features`;
    }

    // -------------------------------------------------------------------------
    // TAB 3: PREPROCESSING & FEATURE LAB
    // -------------------------------------------------------------------------
    function renderPreprocessingLab() {
        const exp = state.experiment;
        const vec = exp.vectorizer;
        $("lab-vocab-pill").textContent = `${vec.terms.length} Terms`;

        const topN = Math.min(80, vec.terms.length);
        let vocabHtml = "";
        for (let i = 0; i < topN; i++) {
            const term = vec.terms[i];
            const isBigram = term.includes(" ");
            const isNeg = term.includes("NOT_");
            let typeBadge = `<span class="tok-chip">Unigram</span>`;
            if (isBigram) typeBadge = `<span class="tok-chip tok-bigram">Bigram</span>`;
            else if (isNeg) typeBadge = `<span class="tok-chip tok-negated">Negated</span>`;
            vocabHtml += `
                <tr>
                    <td style="font-family:var(--font-mono); color:var(--text-muted);">${i + 1}</td>
                    <td style="font-family:var(--font-mono); font-weight:600;">${escapeHtml(term)}</td>
                    <td>${typeBadge}</td>
                    <td style="font-family:var(--font-mono);">${vec.docFreq[i]}</td>
                    <td style="font-family:var(--font-mono); color:#247d87;">${vec.idf[i].toFixed(3)}</td>
                </tr>
            `;
        }
        $("vocab-table-body").innerHTML = vocabHtml;

        // Representative preview: pick 2 positive, 2 neutral, 2 negative
        const samples = [];
        for (const cls of CLASSES) {
            const matches = state.rawRecords.filter(r => String(r.sentiment).toLowerCase() === cls).slice(0, 2);
            samples.push(...matches);
        }

        $("prep-preview-body").innerHTML = samples.map(rec => {
            const { inspected, items } = vec.explainDocument(rec.review_text);
            const cls = String(rec.sentiment).toLowerCase();
            const meta = CLASS_META[cls] || CLASS_META.neutral;
            const toks = inspected.stemmed.slice(0, 12).map(t => `<span class="tok-chip ${t.startsWith("NOT_") ? "tok-negated" : ""}">${escapeHtml(t)}</span>`).join(" ");
            const topTerms = items.slice(0, 4).map(it => `<span class="tok-chip tok-bigram">${escapeHtml(it.term)} (${it.tfidf.toFixed(2)})</span>`).join(" ");
            return `
                <tr>
                    <td style="font-family:var(--font-mono);">${escapeHtml(rec.review_id)}</td>
                    <td><span class="pill ${meta.pill}">${meta.label}</span></td>
                    <td style="max-width:290px;">${escapeHtml(rec.review_text)}</td>
                    <td style="max-width:240px;">${toks}</td>
                    <td style="max-width:240px;">${topTerms}</td>
                </tr>
            `;
        }).join("");
    }

    // -------------------------------------------------------------------------
    // TAB 4: MODEL ARENA & EVALUATION
    // -------------------------------------------------------------------------
    function renderModelArena() {
        const exp = state.experiment;

        // Leaderboard
        $("leaderboard-body").innerHTML = exp.rankedModels.map((m, idx) => {
            const isTop = idx === 0;
            const rankBadge = isTop
                ? `<span class="pill pill-pos">#1 Winner</span>`
                : `<span style="font-family:var(--font-mono); color:var(--text-muted);">#${idx + 1}</span>`;
            return `
                <tr style="${isTop ? "background:rgba(16,185,129,0.06);" : ""}">
                    <td>${rankBadge}</td>
                    <td style="font-weight:700;">${escapeHtml(m.name)}</td>
                    <td style="color:var(--text-secondary);">${escapeHtml(m.family)}</td>
                    <td style="font-family:var(--font-mono); font-weight:700; color:#218957;">${(m.metrics.accuracy * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono);">${(m.metrics.macroPrecision * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono);">${(m.metrics.macroRecall * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono); font-weight:700; color:#d58a68;">${(m.metrics.macroF1 * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono);">${(m.metrics.weightedF1 * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono); color:var(--text-secondary);">${m.trainMs.toFixed(1)}</td>
                </tr>
            `;
        }).join("");

        window.LexiCharts.renderModelComparisonChart($("chart-model-comparison"), exp.rankedModels);
        renderSelectedModelDetails();
    }

    function renderSelectedModelDetails() {
        const exp = state.experiment;
        const m = exp.models[state.selectedCmModel] || exp.bestModel;
        const cm = m.metrics.cm;

        // Confusion Matrix Grid
        const labels = ["Positive", "Neutral", "Negative"];
        let gridHtml = `<div class="cm-grid">
            <div></div>
            <div class="cm-head">Pred: Pos</div>
            <div class="cm-head">Pred: Neu</div>
            <div class="cm-head">Pred: Neg</div>`;

        for (let r = 0; r < 3; r++) {
            const rowSum = cm[r][0] + cm[r][1] + cm[r][2] || 1;
            gridHtml += `<div class="cm-row-label">True: ${labels[r]}</div>`;
            for (let c = 0; c < 3; c++) {
                const val = cm[r][c];
                const pct = ((val / rowSum) * 100).toFixed(0);
                const isDiag = r === c;
                const intensity = Math.min(0.45, (val / rowSum) * 0.42 + (val > 0 ? 0.05 : 0));
                const bg = isDiag
                    ? `rgba(47, 184, 115, ${Math.max(0.12, intensity).toFixed(2)})`
                    : (val > 0 ? `rgba(233, 81, 70, ${intensity.toFixed(2)})` : `rgba(148, 163, 184, 0.08)`);
                const textColor = isDiag ? "#176d43" : (val > 0 ? "#a73730" : "#66746c");
                gridHtml += `
                    <div class="cm-cell" data-cm-r="${r}" data-cm-c="${c}" style="background:${bg}; color:${textColor};">
                        <div class="cm-val">${val}</div>
                        <div class="cm-pct">${pct}%</div>
                    </div>
                `;
            }
        }
        gridHtml += `</div>
            <div style="margin-top:12px; font-size:12px; color:var(--text-secondary);">
                Test Samples: <strong>${m.metrics.total}</strong> · Correct: <strong style="color:#218957;">${m.metrics.correct}</strong> · Misclassified: <strong style="color:#bd4138;">${m.metrics.total - m.metrics.correct}</strong> (click any cell to inspect)
            </div>`;
        $("confusion-matrix-box").innerHTML = gridHtml;

        // Bind CM cell click
        $("confusion-matrix-box").querySelectorAll(".cm-cell").forEach(cell => {
            cell.addEventListener("click", () => {
                const r = parseInt(cell.dataset.cmR, 10);
                const c = parseInt(cell.dataset.cmC, 10);
                openCmModal(m, r, c);
            });
        });

        // Per-class table
        $("perclass-model-subtitle").textContent = `${m.name} — Test Set Support = ${m.metrics.total}`;
        $("perclass-table-body").innerHTML = CLASSES.map(cls => {
            const pc = m.metrics.perClass[cls];
            const meta = CLASS_META[cls];
            return `
                <tr>
                    <td><span class="pill ${meta.pill}">${meta.label}</span></td>
                    <td style="font-family:var(--font-mono);">${(pc.precision * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono);">${(pc.recall * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono); font-weight:700;">${(pc.f1 * 100).toFixed(2)}%</td>
                    <td style="font-family:var(--font-mono); color:var(--text-secondary);">${pc.support}</td>
                </tr>
            `;
        }).join("");

        // Top Discriminative Features
        $("top-features-box").innerHTML = CLASSES.map(cls => {
            const meta = CLASS_META[cls];
            const feats = m.topFeatures[cls] || [];
            const pills = feats.slice(0, 8).map(f =>
                `<span class="tok-chip" style="border-color:${meta.color}55;">${escapeHtml(f.term)}</span>`
            ).join(" ");
            return `
                <div style="margin-bottom:13px;">
                    <div style="font-size:12px; font-weight:700; color:${meta.color}; margin-bottom:6px; text-transform:uppercase; letter-spacing:0.05em;">
                        ${meta.label} Indicators
                    </div>
                    <div style="display:flex; flex-wrap:wrap; gap:6px;">${pills}</div>
                </div>
            `;
        }).join("");
    }

    function openCmModal(modelEntry, r, c) {
        const samples = modelEntry.metrics.cmSamples[r][c];
        const tLabel = CLASS_META[CLASSES[r]].label;
        const pLabel = CLASS_META[CLASSES[c]].label;

        $("cm-modal-title").textContent = `True: ${tLabel} → Predicted: ${pLabel}`;
        $("cm-modal-subtitle").textContent = `${modelEntry.name} · ${samples.length} test review(s)`;

        if (samples.length === 0) {
            $("cm-modal-body").innerHTML = `<p style="color:var(--text-secondary);">Zero reviews in this cell.</p>`;
        } else {
            $("cm-modal-body").innerHTML = samples.map(s => `
                <div style="padding:12px 14px; border-radius:10px; background:rgba(255,255,255,0.03); border:1px solid var(--border-subtle); margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:6px; flex-wrap:wrap; gap:6px;">
                        <span class="font-mono" style="color:var(--accent-cyan);">${escapeHtml(s.record.review_id)} · ${escapeHtml(s.record.product_name)}</span>
                        <span class="font-mono" style="color:var(--text-secondary);">
                            P(Pos)=${(s.probs[0] * 100).toFixed(0)}% · P(Neu)=${(s.probs[1] * 100).toFixed(0)}% · P(Neg)=${(s.probs[2] * 100).toFixed(0)}%
                        </span>
                    </div>
                    <div style="font-size:13.5px; color:var(--text-primary);">${escapeHtml(s.record.review_text)}</div>
                </div>
            `).join("");
        }
        $("cm-modal").classList.add("open");
    }

    // -------------------------------------------------------------------------
    // TAB 5: DATASET EXPLORER & CUSTOM CSV UPLOAD
    // -------------------------------------------------------------------------
    function populateDatasetCategories() {
        const cats = Array.from(new Set(state.rawRecords.map(r => r.product_category || "General"))).sort();
        const sel = $("ds-filter-cat");
        const cur = sel.value;
        sel.innerHTML = `<option value="all">All Categories</option>` +
            cats.map(c => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
        if (cats.includes(cur)) sel.value = cur;
    }

    function getFilteredRecords() {
        const exp = state.experiment;
        if (!exp) return [];
        const q = ($("ds-search").value || "").toLowerCase().trim();
        const cat = $("ds-filter-cat").value;
        const trueCls = $("ds-filter-true").value;
        const status = $("ds-filter-status").value;

        return exp.annotatedRecords.filter(r => {
            if (cat !== "all" && r.product_category !== cat) return false;
            if (trueCls !== "all" && String(r.sentiment).toLowerCase() !== trueCls) return false;
            if (status === "correct" && !r.is_correct) return false;
            if (status === "misclassified" && r.is_correct) return false;
            if (q) {
                const hay = `${r.review_id} ${r.product_name} ${r.review_text}`.toLowerCase();
                if (!hay.includes(q)) return false;
            }
            return true;
        });
    }

    function renderDatasetTable() {
        const filtered = getFilteredRecords();
        const total = filtered.length;
        const maxPage = Math.max(1, Math.ceil(total / state.dsPageSize));
        if (state.dsPage > maxPage) state.dsPage = maxPage;

        const startIdx = (state.dsPage - 1) * state.dsPageSize;
        const pageRows = filtered.slice(startIdx, startIdx + state.dsPageSize);

        $("dataset-table-body").innerHTML = pageRows.map(r => {
            const tMeta = CLASS_META[String(r.sentiment).toLowerCase()] || CLASS_META.neutral;
            const pMeta = CLASS_META[r.predicted_sentiment] || CLASS_META.neutral;
            return `
                <tr style="${!r.is_correct ? "background:rgba(244,63,94,0.05);" : ""}">
                    <td style="font-family:var(--font-mono); white-space:nowrap;">${escapeHtml(r.review_id)}</td>
                    <td style="white-space:nowrap;">${escapeHtml(r.product_category)}</td>
                    <td style="white-space:nowrap;">${escapeHtml(r.product_name)}</td>
                    <td style="font-family:var(--font-mono); color:#c59b2d;">${r.rating}★</td>
                    <td style="min-width:260px;">${escapeHtml(r.review_text)}</td>
                    <td><span class="pill ${tMeta.pill}">${tMeta.label}</span></td>
                    <td>
                        <span class="pill ${pMeta.pill}">${pMeta.label} ${(r.confidence * 100).toFixed(0)}%</span>
                    </td>
                    <td style="font-family:var(--font-mono); font-size:12px; color:${r.split === "Test" ? "#247d87" : "var(--text-muted)"};">${r.split}</td>
                </tr>
            `;
        }).join("");

        $("ds-pagination-info").textContent = total === 0
            ? "No matching records"
            : `Showing ${startIdx + 1}–${Math.min(startIdx + state.dsPageSize, total)} of ${total} records (Page ${state.dsPage}/${maxPage})`;
        $("ds-prev-page").disabled = state.dsPage <= 1;
        $("ds-next-page").disabled = state.dsPage >= maxPage;
    }

    function parseCsvText(csvText) {
        const lines = [];
        let cur = "";
        let row = [];
        let inQuotes = false;

        for (let i = 0; i < csvText.length; i++) {
            const ch = csvText[i];
            if (ch === "\"") {
                if (inQuotes && csvText[i + 1] === "\"") {
                    cur += "\"";
                    i++;
                } else {
                    inQuotes = !inQuotes;
                }
            } else if (ch === "," && !inQuotes) {
                row.push(cur.trim());
                cur = "";
            } else if ((ch === "\n" || ch === "\r") && !inQuotes) {
                if (ch === "\r" && csvText[i + 1] === "\n") i++;
                row.push(cur.trim());
                if (row.some(cell => cell !== "")) lines.push(row);
                row = [];
                cur = "";
            } else {
                cur += ch;
            }
        }
        if (cur !== "" || row.length > 0) {
            row.push(cur.trim());
            if (row.some(cell => cell !== "")) lines.push(row);
        }
        if (lines.length < 2) return [];

        const headers = lines[0].map(h => h.toLowerCase().trim());
        const textIdx = headers.findIndex(h => h.includes("review") || h.includes("text") || h.includes("comment"));
        const sentIdx = headers.findIndex(h => h.includes("sentiment") || h.includes("label") || h.includes("class"));
        const catIdx = headers.findIndex(h => h.includes("category"));
        const prodIdx = headers.findIndex(h => h.includes("product"));
        const rateIdx = headers.findIndex(h => h.includes("rating") || h.includes("star"));
        const dateIdx = headers.findIndex(h => h.includes("date"));

        if (textIdx === -1 || sentIdx === -1) return null;

        const labelValues = new Set(lines.slice(1).map(cols => (cols[sentIdx] || "").toLowerCase().trim()).filter(Boolean));
        const binaryZeroOne = labelValues.size === 2 && labelValues.has("0") && labelValues.has("1");
        const out = [];
        for (let i = 1; i < lines.length; i++) {
            const cols = lines[i];
            const rawSent = (cols[sentIdx] || "").toLowerCase().trim();
            let normSent = "";
            if (rawSent.startsWith("pos") || rawSent === "1" || rawSent === "5" || rawSent === "4") normSent = "positive";
            else if (rawSent.startsWith("neg") || rawSent === "-1") normSent = "negative";
            else if (rawSent.startsWith("neu") || (rawSent === "0" && !binaryZeroOne) || rawSent === "3") normSent = "neutral";
            if (binaryZeroOne && rawSent === "0") normSent = "negative";
            if (!normSent || !cols[textIdx]) continue;

            out.push({
                review_id: `CSV-${String(out.length + 1).padStart(4, "0")}`,
                product_category: catIdx >= 0 && cols[catIdx] ? cols[catIdx] : "Custom Upload",
                product_name: prodIdx >= 0 && cols[prodIdx] ? cols[prodIdx] : "Uploaded Item",
                rating: rateIdx >= 0 ? (parseInt(cols[rateIdx], 10) || 3) : (normSent === "positive" ? 5 : normSent === "negative" ? 1 : 3),
                review_text: cols[textIdx],
                verified_purchase: "True",
                review_date: dateIdx >= 0 && cols[dateIdx] ? cols[dateIdx] : "2026-06-01",
                sentiment: normSent
            });
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // EVENT BINDINGS & INIT
    // -------------------------------------------------------------------------
    function bindEvents() {
        document.querySelectorAll(".nav-btn").forEach(btn => {
            btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        $("mobile-menu-btn").addEventListener("click", () => {
            $("sidebar").classList.toggle("open");
        });

        $("btn-goto-analyzer").addEventListener("click", () => switchTab("analyzer"));

        $("btn-retrain-top").addEventListener("click", () => {
            runMiningPipeline(true);
            showToast("All 4 models retrained successfully!");
        });

        $("btn-apply-pipeline").addEventListener("click", () => {
            runMiningPipeline(true);
            showToast("Pipeline updated & models retrained!");
        });

        // Live analyzer debounce
        let analyzeTimer = null;
        $("analyzer-input").addEventListener("input", () => {
            clearTimeout(analyzeTimer);
            analyzeTimer = setTimeout(renderAnalyzer, 120);
        });

        $("btn-run-analyze").addEventListener("click", renderAnalyzer);

        $("analyzer-model-select").addEventListener("change", (e) => {
            e.target.dataset.userChanged = "1";
            state.selectedAnalyzerModel = e.target.value;
            renderAnalyzer();
        });

        $("preset-chips").querySelectorAll(".preset-chip").forEach(chip => {
            chip.addEventListener("click", () => {
                $("analyzer-input").value = chip.dataset.text;
                renderAnalyzer();
            });
        });

        // Confusion Matrix model switcher
        $("cm-model-select").addEventListener("change", (e) => {
            e.target.dataset.userChanged = "1";
            state.selectedCmModel = e.target.value;
            renderSelectedModelDetails();
        });

        // Modal close
        $("cm-modal-close").addEventListener("click", () => $("cm-modal").classList.remove("open"));
        $("cm-modal").addEventListener("click", (e) => {
            if (e.target === $("cm-modal")) $("cm-modal").classList.remove("open");
        });

        // 5-Fold Cross Validation button
        $("btn-run-cv").addEventListener("click", () => {
            const opts = getPipelineOptionsFromUI();
            const cv = window.LexiModels.runStratifiedKFold(state.rawRecords, opts.prepConfig, 5, 42);
            state.cvResults = cv;
            const box = $("cv-results-box");
            box.style.display = "block";
            const rows = Object.values(cv).map(r => `
                <tr>
                    <td style="font-weight:700;">${escapeHtml(r.name)}</td>
                    <td class="font-mono" style="color:#218957;">${(r.meanAcc * 100).toFixed(2)}% &plusmn; ${(r.stdAcc * 100).toFixed(2)}%</td>
                    <td class="font-mono" style="color:#d58a68;"><strong>${(r.meanF1 * 100).toFixed(2)}%</strong></td>
                    <td class="font-mono" style="font-size:11.5px; color:var(--text-secondary);">[${r.foldAcc.map(a => (a * 100).toFixed(1) + "%").join(", ")}]</td>
                </tr>
            `).join("");

            box.innerHTML = `
                <div style="font-size:13px; font-weight:700; margin-bottom:10px; color:#247d87;">5-Fold Stratified Cross-Validation Results</div>
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr><th>Model</th><th>Mean Accuracy (&plusmn; SD)</th><th>Mean Macro F1</th><th>Per-Fold Accuracies</th></tr>
                        </thead>
                        <tbody>${rows}</tbody>
                    </table>
                </div>
            `;
            showToast("5-Fold Cross-Validation completed!");
        });

        // Dataset Explorer Filters
        ["ds-search", "ds-filter-cat", "ds-filter-true", "ds-filter-status"].forEach(id => {
            $(id).addEventListener("input", () => {
                state.dsPage = 1;
                renderDatasetTable();
            });
            $(id).addEventListener("change", () => {
                state.dsPage = 1;
                renderDatasetTable();
            });
        });

        $("ds-prev-page").addEventListener("click", () => {
            if (state.dsPage > 1) { state.dsPage--; renderDatasetTable(); }
        });
        $("ds-next-page").addEventListener("click", () => {
            state.dsPage++; renderDatasetTable();
        });

        // Custom CSV Upload
        $("csv-upload-input").addEventListener("change", (e) => {
            const file = e.target.files[0];
            if (!file) return;
            if (file.size > 25 * 1024 * 1024) {
                showToast("Large CSVs must be trained with the Python pipeline; see README for the --data command.");
                e.target.value = "";
                return;
            }
            const reader = new FileReader();
            reader.onload = () => {
                const parsed = parseCsvText(String(reader.result || ""));
                if (!parsed || parsed.length < 15) {
                    showToast("CSV needs a review/text column and sentiment/label column (min 15 rows).");
                    return;
                }
                state.rawRecords = parsed;
                state.prevBestAcc = null;
                state.dsPage = 1;
                runMiningPipeline(false);
                const hasNeutral = parsed.some(record => record.sentiment === "neutral");
                showToast(hasNeutral
                    ? `Loaded ${parsed.length} custom reviews & retrained models!`
                    : `Loaded ${parsed.length} binary-labeled reviews; no neutral examples are available.`);
            };
            reader.readAsText(file);
            e.target.value = "";
        });

        $("btn-reset-dataset").addEventListener("click", () => {
            state.rawRecords = [...(window.DEFAULT_REVIEWS_DATASET || [])];
            state.prevBestAcc = null;
            state.dsPage = 1;
            runMiningPipeline(false);
            showToast("Reset to default 600-review dataset!");
        });
    }

    window.AppActions = { switchTab };

    document.addEventListener("DOMContentLoaded", () => {
        state.rawRecords = [...(window.DEFAULT_REVIEWS_DATASET || [])];
        bindEvents();
        runMiningPipeline(false);
    });
})();
