/**
 * LexiMine Sentiment Classification & Evaluation Engine
 * Implements 4 authentic text-mining classifiers on sparse TF-IDF matrices:
 *   1. Multinomial Naive Bayes (MNB)
 *   2. Complement Naive Bayes (CNB)
 *   3. Multinomial Logistic Regression (Softmax + L2 via SGD)
 *   4. Linear Support Vector Machine (One-vs-Rest Hinge Loss + L2 via SGD)
 */

(function (global) {
    "use strict";

    const CLASSES = ["positive", "neutral", "negative"];
    const CLASS_TO_IDX = { positive: 0, neutral: 1, negative: 2 };

    function mulberry32(seed) {
        let a = seed >>> 0;
        return function () {
            a |= 0; a = (a + 0x6D2B79F5) | 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }

    function stratifiedSplit(records, testRatio = 0.2, seed = 42) {
        const rng = mulberry32(seed);
        const buckets = { positive: [], neutral: [], negative: [] };
        for (const r of records) {
            const s = String(r.sentiment || "").toLowerCase().trim();
            if (buckets[s]) buckets[s].push(r);
        }

        const train = [];
        const test = [];

        for (const cls of CLASSES) {
            const arr = [...buckets[cls]];
            for (let i = arr.length - 1; i > 0; i--) {
                const j = Math.floor(rng() * (i + 1));
                const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            }
            const nTest = Math.max(1, Math.round(arr.length * testRatio));
            for (let i = 0; i < arr.length; i++) {
                if (i < nTest) test.push(arr[i]);
                else train.push(arr[i]);
            }
        }

        // Shuffle train and test
        const shuffle = (a) => {
            for (let i = a.length - 1; i > 0; i--) {
                const j = Math.floor(rng() * (i + 1));
                const tmp = a[i]; a[i] = a[j]; a[j] = tmp;
            }
            return a;
        };
        return { train: shuffle(train), test: shuffle(test) };
    }

    function softmax(logits) {
        let maxL = -Infinity;
        for (let i = 0; i < logits.length; i++) {
            if (logits[i] > maxL) maxL = logits[i];
        }
        const exps = new Float64Array(logits.length);
        let sum = 0;
        for (let i = 0; i < logits.length; i++) {
            const e = Math.exp(logits[i] - maxL);
            exps[i] = e;
            sum += e;
        }
        const probs = new Array(logits.length);
        for (let i = 0; i < logits.length; i++) {
            probs[i] = sum > 0 ? exps[i] / sum : 1 / logits.length;
        }
        return probs;
    }

    // 1. Multinomial Naive Bayes
    class MultinomialNBClassifier {
        constructor(alpha = 1.0) {
            this.id = "mnb";
            this.name = "Multinomial Naive Bayes";
            this.shortName = "Multinomial NB";
            this.family = "Probabilistic Generative";
            this.alpha = alpha;
            this.classLogPriors = new Float64Array(3);
            this.featureLogProb = [];
            this.vocabSize = 0;
        }

        fit(X, y, vocabSize) {
            this.vocabSize = vocabSize;
            const classCounts = [0, 0, 0];
            const featureSums = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];
            const totalWeightPerClass = new Float64Array(3);

            for (let i = 0; i < X.length; i++) {
                const c = y[i];
                classCounts[c]++;
                const vec = X[i];
                for (let k = 0; k < vec.length; k++) {
                    const [idx, val] = vec[k];
                    featureSums[c][idx] += val;
                    totalWeightPerClass[c] += val;
                }
            }

            const nDocs = X.length;
            this.featureLogProb = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];

            for (let c = 0; c < 3; c++) {
                this.classLogPriors[c] = Math.log((classCounts[c] + 1e-9) / nDocs);
                const denom = totalWeightPerClass[c] + this.alpha * vocabSize;
                for (let v = 0; v < vocabSize; v++) {
                    this.featureLogProb[c][v] = Math.log((featureSums[c][v] + this.alpha) / denom);
                }
            }
        }

        predictScores(vec) {
            const scores = [0, 0, 0];
            for (let c = 0; c < 3; c++) {
                let s = this.classLogPriors[c];
                const flp = this.featureLogProb[c];
                for (let k = 0; k < vec.length; k++) {
                    const [idx, val] = vec[k];
                    s += val * flp[idx];
                }
                scores[c] = s;
            }
            return scores;
        }

        predictProbaOne(vec) {
            return softmax(this.predictScores(vec));
        }

        predict(X) {
            return X.map(vec => {
                const probs = this.predictProbaOne(vec);
                let best = 0;
                if (probs[1] > probs[best]) best = 1;
                if (probs[2] > probs[best]) best = 2;
                return { predIdx: best, probs };
            });
        }

        getFeatureWeightsForClass(c) {
            return this.featureLogProb[c];
        }
    }

    // 2. Complement Naive Bayes (Rennie et al., 2003)
    class ComplementNBClassifier {
        constructor(alpha = 0.8) {
            this.id = "cnb";
            this.name = "Complement Naive Bayes";
            this.shortName = "Complement NB";
            this.family = "Complement Generative";
            this.alpha = alpha;
            this.weights = [];
            this.vocabSize = 0;
        }

        fit(X, y, vocabSize) {
            this.vocabSize = vocabSize;
            const totalFeatureSums = new Float64Array(vocabSize);
            let grandTotal = 0;
            const classFeatureSums = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];
            const classTotals = new Float64Array(3);

            for (let i = 0; i < X.length; i++) {
                const c = y[i];
                const vec = X[i];
                for (let k = 0; k < vec.length; k++) {
                    const [idx, val] = vec[k];
                    classFeatureSums[c][idx] += val;
                    classTotals[c] += val;
                    totalFeatureSums[idx] += val;
                    grandTotal += val;
                }
            }

            this.weights = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];

            for (let c = 0; c < 3; c++) {
                const compTotal = grandTotal - classTotals[c];
                const denom = compTotal + this.alpha * vocabSize;
                let l1Norm = 0;
                for (let v = 0; v < vocabSize; v++) {
                    const compCount = totalFeatureSums[v] - classFeatureSums[c][v];
                    // Negative log complement likelihood: higher means strongly associated with class c
                    const w = -Math.log((compCount + this.alpha) / denom);
                    this.weights[c][v] = w;
                    l1Norm += Math.abs(w);
                }
                if (l1Norm > 0) {
                    const scale = vocabSize / l1Norm;
                    for (let v = 0; v < vocabSize; v++) {
                        this.weights[c][v] *= scale;
                    }
                }
            }
        }

        predictScores(vec) {
            const scores = [0, 0, 0];
            for (let c = 0; c < 3; c++) {
                let s = 0;
                const wc = this.weights[c];
                for (let k = 0; k < vec.length; k++) {
                    const [idx, val] = vec[k];
                    s += val * wc[idx];
                }
                scores[c] = s;
            }
            return scores;
        }

        predictProbaOne(vec) {
            return softmax(this.predictScores(vec));
        }

        predict(X) {
            return X.map(vec => {
                const probs = this.predictProbaOne(vec);
                let best = 0;
                if (probs[1] > probs[best]) best = 1;
                if (probs[2] > probs[best]) best = 2;
                return { predIdx: best, probs };
            });
        }

        getFeatureWeightsForClass(c) {
            return this.weights[c];
        }
    }

    // 3. Multinomial Logistic Regression (Softmax + L2 Regularization via SGD)
    class LogisticRegressionClassifier {
        constructor(lr = 0.65, reg = 0.0008, epochs = 35, seed = 42) {
            this.id = "logreg";
            this.name = "Logistic Regression (L2)";
            this.shortName = "Logistic Reg.";
            this.family = "Discriminative Linear";
            this.lr = lr;
            this.reg = reg;
            this.epochs = epochs;
            this.seed = seed;
            this.weights = [];
            this.bias = new Float64Array(3);
            this.vocabSize = 0;
        }

        fit(X, y, vocabSize) {
            this.vocabSize = vocabSize;
            this.weights = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];
            this.bias = new Float64Array(3);

            const n = X.length;
            const indices = new Int32Array(n);
            for (let i = 0; i < n; i++) indices[i] = i;
            const rng = mulberry32(this.seed);

            for (let epoch = 0; epoch < this.epochs; epoch++) {
                // Fisher-Yates shuffle
                for (let i = n - 1; i > 0; i--) {
                    const j = Math.floor(rng() * (i + 1));
                    const tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
                }
                const eta = this.lr / (1 + 0.04 * epoch);

                for (let step = 0; step < n; step++) {
                    const i = indices[step];
                    const vec = X[i];
                    const target = y[i];

                    const logits = [this.bias[0], this.bias[1], this.bias[2]];
                    for (let c = 0; c < 3; c++) {
                        const wc = this.weights[c];
                        for (let k = 0; k < vec.length; k++) {
                            logits[c] += wc[vec[k][0]] * vec[k][1];
                        }
                    }
                    const probs = softmax(logits);

                    // Update weights with L2 decay on active features + occasional full decay
                    for (let c = 0; c < 3; c++) {
                        const err = probs[c] - (c === target ? 1 : 0);
                        this.bias[c] -= eta * err;
                        const wc = this.weights[c];
                        for (let k = 0; k < vec.length; k++) {
                            const [idx, val] = vec[k];
                            wc[idx] -= eta * (err * val + this.reg * wc[idx]);
                        }
                    }
                }

                // Epoch-end L2 shrinkage across all weights
                const decay = Math.max(0, 1 - eta * this.reg * 4);
                for (let c = 0; c < 3; c++) {
                    const wc = this.weights[c];
                    for (let v = 0; v < vocabSize; v++) wc[v] *= decay;
                }
            }
        }

        predictScores(vec) {
            const logits = [this.bias[0], this.bias[1], this.bias[2]];
            for (let c = 0; c < 3; c++) {
                const wc = this.weights[c];
                for (let k = 0; k < vec.length; k++) {
                    logits[c] += wc[vec[k][0]] * vec[k][1];
                }
            }
            return logits;
        }

        predictProbaOne(vec) {
            return softmax(this.predictScores(vec));
        }

        predict(X) {
            return X.map(vec => {
                const probs = this.predictProbaOne(vec);
                let best = 0;
                if (probs[1] > probs[best]) best = 1;
                if (probs[2] > probs[best]) best = 2;
                return { predIdx: best, probs };
            });
        }

        getFeatureWeightsForClass(c) {
            return this.weights[c];
        }
    }

    // 4. Linear SVM (One-vs-Rest Hinge Loss + L2 Regularization via SGD)
    class LinearSVMClassifier {
        constructor(lr = 0.45, reg = 0.0012, epochs = 35, seed = 99) {
            this.id = "svm";
            this.name = "Linear SVM (One-vs-Rest)";
            this.shortName = "Linear SVM";
            this.family = "Max-Margin Kernel/Linear";
            this.lr = lr;
            this.reg = reg;
            this.epochs = epochs;
            this.seed = seed;
            this.weights = [];
            this.bias = new Float64Array(3);
            this.vocabSize = 0;
        }

        fit(X, y, vocabSize) {
            this.vocabSize = vocabSize;
            this.weights = [
                new Float64Array(vocabSize),
                new Float64Array(vocabSize),
                new Float64Array(vocabSize)
            ];
            this.bias = new Float64Array(3);

            const n = X.length;
            const indices = new Int32Array(n);
            for (let i = 0; i < n; i++) indices[i] = i;
            const rng = mulberry32(this.seed);

            for (let epoch = 0; epoch < this.epochs; epoch++) {
                for (let i = n - 1; i > 0; i--) {
                    const j = Math.floor(rng() * (i + 1));
                    const tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
                }
                const eta = this.lr / (1 + 0.05 * epoch);

                for (let step = 0; step < n; step++) {
                    const i = indices[step];
                    const vec = X[i];
                    const trueClass = y[i];

                    for (let c = 0; c < 3; c++) {
                        const yBin = (trueClass === c) ? 1 : -1;
                        const wc = this.weights[c];
                        let score = this.bias[c];
                        for (let k = 0; k < vec.length; k++) {
                            score += wc[vec[k][0]] * vec[k][1];
                        }
                        const margin = yBin * score;
                        if (margin < 1) {
                            this.bias[c] += eta * yBin * 0.5;
                            for (let k = 0; k < vec.length; k++) {
                                const [idx, val] = vec[k];
                                wc[idx] = wc[idx] * (1 - eta * this.reg) + eta * yBin * val;
                            }
                        } else {
                            for (let k = 0; k < vec.length; k++) {
                                const idx = vec[k][0];
                                wc[idx] *= (1 - eta * this.reg);
                            }
                        }
                    }
                }

                const decay = Math.max(0, 1 - eta * this.reg * 2);
                for (let c = 0; c < 3; c++) {
                    const wc = this.weights[c];
                    for (let v = 0; v < vocabSize; v++) wc[v] *= decay;
                }
            }
        }

        predictScores(vec) {
            const scores = [this.bias[0], this.bias[1], this.bias[2]];
            for (let c = 0; c < 3; c++) {
                const wc = this.weights[c];
                for (let k = 0; k < vec.length; k++) {
                    scores[c] += wc[vec[k][0]] * vec[k][1];
                }
            }
            return scores;
        }

        predictProbaOne(vec) {
            // Temperature-scaled softmax over SVM margins for calibrated probability view
            const scores = this.predictScores(vec).map(s => s * 2.2);
            return softmax(scores);
        }

        predict(X) {
            return X.map(vec => {
                const scores = this.predictScores(vec);
                let best = 0;
                if (scores[1] > scores[best]) best = 1;
                if (scores[2] > scores[best]) best = 2;
                const probs = softmax(scores.map(s => s * 2.2));
                return { predIdx: best, probs, rawScores: scores };
            });
        }

        getFeatureWeightsForClass(c) {
            return this.weights[c];
        }
    }

    function computeMetrics(yTrue, preds, testRecords) {
        // 3x3 confusion matrix: cm[trueIdx][predIdx]
        const cm = [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ];
        const cmSamples = [
            [[], [], []],
            [[], [], []],
            [[], [], []]
        ];

        let correct = 0;
        for (let i = 0; i < yTrue.length; i++) {
            const t = yTrue[i];
            const p = preds[i].predIdx;
            cm[t][p]++;
            cmSamples[t][p].push({
                record: testRecords[i],
                probs: preds[i].probs,
                trueClass: CLASSES[t],
                predClass: CLASSES[p]
            });
            if (t === p) correct++;
        }

        const total = yTrue.length || 1;
        const accuracy = correct / total;

        const perClass = {};
        let macroP = 0, macroR = 0, macroF1 = 0, weightedF1 = 0;

        for (let c = 0; c < 3; c++) {
            const tp = cm[c][c];
            let fp = 0, fn = 0, support = 0;
            for (let j = 0; j < 3; j++) {
                support += cm[c][j];
                if (j !== c) {
                    fn += cm[c][j];
                    fp += cm[j][c];
                }
            }
            const precision = (tp + fp) > 0 ? tp / (tp + fp) : 0;
            const recall = (tp + fn) > 0 ? tp / (tp + fn) : 0;
            const f1 = (precision + recall) > 0 ? (2 * precision * recall) / (precision + recall) : 0;

            perClass[CLASSES[c]] = { precision, recall, f1, support, tp, fp, fn };
            macroP += precision;
            macroR += recall;
            macroF1 += f1;
            weightedF1 += f1 * (support / total);
        }

        return {
            accuracy,
            correct,
            total,
            macroPrecision: macroP / 3,
            macroRecall: macroR / 3,
            macroF1: macroF1 / 3,
            weightedF1,
            perClass,
            cm,
            cmSamples
        };
    }

    function extractTopFeatures(model, vectorizer, topN = 10) {
        const result = {};
        const terms = vectorizer.terms;
        const V = terms.length;
        const w0 = model.getFeatureWeightsForClass(0);
        const w1 = model.getFeatureWeightsForClass(1);
        const w2 = model.getFeatureWeightsForClass(2);
        const allW = [w0, w1, w2];

        for (let c = 0; c < 3; c++) {
            const cls = CLASSES[c];
            const scored = [];
            const wc = allW[c];
            const otherA = allW[(c + 1) % 3];
            const otherB = allW[(c + 2) % 3];

            for (let v = 0; v < V; v++) {
                // Discriminative score: weight for class c minus max weight of other two classes
                const contrast = wc[v] - 0.5 * (otherA[v] + otherB[v]);
                scored.push({ term: terms[v], weight: wc[v], contrast });
            }
            scored.sort((a, b) => b.contrast - a.contrast);
            result[cls] = scored.slice(0, topN);
        }
        return result;
    }

    function explainPrediction(model, vectorizer, rawText) {
        const { inspected, items } = vectorizer.explainDocument(rawText);
        // Build sparse vector
        const vec = items.map(it => [it.idx, it.tfidf]);
        const probs = model.predictProbaOne(vec);
        let bestIdx = 0;
        if (probs[1] > probs[bestIdx]) bestIdx = 1;
        if (probs[2] > probs[bestIdx]) bestIdx = 2;

        const w0 = model.getFeatureWeightsForClass(0);
        const w1 = model.getFeatureWeightsForClass(1);
        const w2 = model.getFeatureWeightsForClass(2);
        const allW = [w0, w1, w2];

        const tokenContributions = items.map(it => {
            const c0 = w0[it.idx] * it.tfidf;
            const c1 = w1[it.idx] * it.tfidf;
            const c2 = w2[it.idx] * it.tfidf;
            const avgOther = 0.5 * (allW[(bestIdx + 1) % 3][it.idx] + allW[(bestIdx + 2) % 3][it.idx]);
            const netPush = (allW[bestIdx][it.idx] - avgOther) * it.tfidf;
            // Also compute polarity direction: positive vs negative lean
            const polarityScore = (w0[it.idx] - w2[it.idx]) * it.tfidf;
            return {
                term: it.term,
                tfidf: it.tfidf,
                rawTf: it.rawTf,
                idf: it.idf,
                netPush,
                polarityScore,
                classScores: { positive: c0, neutral: c1, negative: c2 }
            };
        });

        tokenContributions.sort((a, b) => Math.abs(b.netPush) - Math.abs(a.netPush));

        return {
            predictedClass: CLASSES[bestIdx],
            confidence: probs[bestIdx],
            probs: { positive: probs[0], neutral: probs[1], negative: probs[2] },
            inspected,
            tfidfItems: items,
            tokenContributions
        };
    }

    // 5-Fold Stratified Cross Validation for the best / all models
    function runStratifiedKFold(records, prepConfig, k = 5, seed = 42) {
        const rng = mulberry32(seed);
        const buckets = { positive: [], neutral: [], negative: [] };
        for (const r of records) {
            const s = String(r.sentiment || "").toLowerCase().trim();
            if (buckets[s]) buckets[s].push(r);
        }
        const folds = Array.from({ length: k }, () => []);
        for (const cls of CLASSES) {
            const arr = [...buckets[cls]];
            for (let i = arr.length - 1; i > 0; i--) {
                const j = Math.floor(rng() * (i + 1));
                const tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            }
            arr.forEach((rec, idx) => folds[idx % k].push(rec));
        }

        const modelFactories = [
            { id: "mnb", name: "Multinomial NB", create: () => new MultinomialNBClassifier(1.0) },
            { id: "cnb", name: "Complement NB", create: () => new ComplementNBClassifier(0.8) },
            { id: "logreg", name: "Logistic Regression", create: () => new LogisticRegressionClassifier(0.65, 0.0008, 30, 42) },
            { id: "svm", name: "Linear SVM", create: () => new LinearSVMClassifier(0.45, 0.0012, 30, 99) }
        ];

        const cvResults = {};
        for (const mf of modelFactories) {
            cvResults[mf.id] = { id: mf.id, name: mf.name, foldAcc: [], foldF1: [] };
        }

        for (let f = 0; f < k; f++) {
            const testFold = folds[f];
            const trainFold = [];
            for (let j = 0; j < k; j++) {
                if (j !== f) trainFold.push(...folds[j]);
            }
            const vec = new global.LexiPreprocessor.TfidfVectorizer(prepConfig);
            const XTrain = vec.fitTransform(trainFold.map(r => r.review_text));
            const yTrain = trainFold.map(r => CLASS_TO_IDX[String(r.sentiment).toLowerCase().trim()]);
            const XTest = vec.transform(testFold.map(r => r.review_text));
            const yTest = testFold.map(r => CLASS_TO_IDX[String(r.sentiment).toLowerCase().trim()]);

            for (const mf of modelFactories) {
                const clf = mf.create();
                clf.fit(XTrain, yTrain, vec.terms.length);
                const preds = clf.predict(XTest);
                const m = computeMetrics(yTest, preds, testFold);
                cvResults[mf.id].foldAcc.push(m.accuracy);
                cvResults[mf.id].foldF1.push(m.macroF1);
            }
        }

        for (const id of Object.keys(cvResults)) {
            const r = cvResults[id];
            const meanAcc = r.foldAcc.reduce((a, b) => a + b, 0) / k;
            const meanF1 = r.foldF1.reduce((a, b) => a + b, 0) / k;
            const stdAcc = Math.sqrt(r.foldAcc.reduce((a, b) => a + Math.pow(b - meanAcc, 2), 0) / k);
            r.meanAcc = meanAcc;
            r.meanF1 = meanF1;
            r.stdAcc = stdAcc;
        }
        return cvResults;
    }

    function runFullExperiment(records, options = {}) {
        const testRatio = options.testRatio || 0.2;
        const seed = options.seed || 42;
        const nbAlpha = options.nbAlpha !== undefined ? options.nbAlpha : 1.0;
        const regStrength = options.regStrength !== undefined ? options.regStrength : 0.0008;
        const prepConfig = Object.assign({}, global.LexiPreprocessor.DEFAULT_CONFIG, options.prepConfig || {});

        const t0 = performance.now();
        const { train, test } = stratifiedSplit(records, testRatio, seed);

        const vectorizer = new global.LexiPreprocessor.TfidfVectorizer(prepConfig);
        const tVecStart = performance.now();
        const XTrain = vectorizer.fitTransform(train.map(r => r.review_text));
        const XTest = vectorizer.transform(test.map(r => r.review_text));
        const vecTimeMs = performance.now() - tVecStart;

        const yTrain = train.map(r => CLASS_TO_IDX[String(r.sentiment).toLowerCase().trim()]);
        const yTest = test.map(r => CLASS_TO_IDX[String(r.sentiment).toLowerCase().trim()]);
        const V = vectorizer.terms.length;

        const classifiers = [
            new MultinomialNBClassifier(nbAlpha),
            new ComplementNBClassifier(Math.max(0.1, nbAlpha * 0.8)),
            new LogisticRegressionClassifier(0.65, regStrength, 35, seed),
            new LinearSVMClassifier(0.45, regStrength * 1.4, 35, seed + 57)
        ];

        const models = {};
        const modelList = [];

        for (const clf of classifiers) {
            const tTrain0 = performance.now();
            clf.fit(XTrain, yTrain, V);
            const trainMs = performance.now() - tTrain0;

            const tInf0 = performance.now();
            const testPreds = clf.predict(XTest);
            const inferMs = performance.now() - tInf0;

            const trainPreds = clf.predict(XTrain);
            const trainMetrics = computeMetrics(yTrain, trainPreds, train);
            const testMetrics = computeMetrics(yTest, testPreds, test);
            const topFeatures = extractTopFeatures(clf, vectorizer, 12);

            const entry = {
                id: clf.id,
                name: clf.name,
                shortName: clf.shortName,
                family: clf.family,
                classifier: clf,
                trainMs,
                inferMs,
                trainAccuracy: trainMetrics.accuracy,
                metrics: testMetrics,
                topFeatures,
                testPreds
            };
            models[clf.id] = entry;
            modelList.push(entry);
        }

        // Rank models by Macro F1 then Accuracy
        const ranked = [...modelList].sort((a, b) => {
            const diffF1 = b.metrics.macroF1 - a.metrics.macroF1;
            if (Math.abs(diffF1) > 1e-6) return diffF1;
            return b.metrics.accuracy - a.metrics.accuracy;
        });

        const bestModel = ranked[0];

        // Annotate full dataset predictions from the best model for the review explorer
        const XAll = vectorizer.transform(records.map(r => r.review_text));
        const allPreds = bestModel.classifier.predict(XAll);
        const testIdSet = new Set(test.map(r => r.review_id));

        const annotatedRecords = records.map((rec, idx) => {
            const p = allPreds[idx];
            const predLabel = CLASSES[p.predIdx];
            const trueLabel = String(rec.sentiment).toLowerCase().trim();
            return Object.assign({}, rec, {
                split: testIdSet.has(rec.review_id) ? "Test" : "Train",
                predicted_sentiment: predLabel,
                confidence: p.probs[p.predIdx],
                probs: { positive: p.probs[0], neutral: p.probs[1], negative: p.probs[2] },
                is_correct: predLabel === trueLabel
            });
        });

        return {
            totalTimeMs: performance.now() - t0,
            vecTimeMs,
            prepConfig,
            testRatio,
            seed,
            trainCount: train.length,
            testCount: test.length,
            vocabSize: V,
            vectorizer,
            models,
            modelList,
            rankedModels: ranked,
            bestModel,
            trainRecords: train,
            testRecords: test,
            annotatedRecords
        };
    }

    global.LexiModels = {
        CLASSES,
        CLASS_TO_IDX,
        MultinomialNBClassifier,
        ComplementNBClassifier,
        LogisticRegressionClassifier,
        LinearSVMClassifier,
        runFullExperiment,
        runStratifiedKFold,
        explainPrediction
    };
})(window);
