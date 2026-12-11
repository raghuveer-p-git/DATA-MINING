/**
 * LexiMine NLP Preprocessor & TF-IDF Vectorizer
 * Implements authentic text-mining preprocessing stages:
 *   1. Noise Removal (HTML tags, entities, URLs, whitespace)
 *   2. Emoticon/Emoji Signal Extraction & Contraction Expansion
 *   3. Tokenization
 *   4. Sentiment-Aware Stopword Filtering (preserves negation & contrast cues)
 *   5. Porter Stemming (1980 algorithm)
 *   6. Negation Scope Tagging (NOT_<token>)
 *   7. N-gram Extraction (Unigrams + Bigrams) & Sublinear L2-Normalized TF-IDF
 */

(function (global) {
    "use strict";

    const STOPWORDS = new Set([
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "by", "could", "did", "do", "does", "doing", "down", "during",
        "each", "few", "for", "from", "further", "had", "has", "have", "having", "he",
        "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my",
        "myself", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
        "yourself", "yourselves", "also", "get", "got", "one", "two", "even", "really",
        "much", "well", "thing", "product", "item"
    ]);

    // Negation and contrast tokens intentionally kept out of stopwords
    const NEGATION_CUES = new Set([
        "not", "no", "never", "neither", "nor", "cannot", "hardly", "barely", "scarcely", "without"
    ]);

    const CONTRACTIONS = [
        [/\bwon't\b/g, "will not"],
        [/\bcan't\b/g, "cannot"],
        [/\bcannot\b/g, "cannot"],
        [/\bshan't\b/g, "shall not"],
        [/\bdon't\b/g, "do not"],
        [/\bdoesn't\b/g, "does not"],
        [/\bdidn't\b/g, "did not"],
        [/\bisn't\b/g, "is not"],
        [/\baren't\b/g, "are not"],
        [/\bwasn't\b/g, "was not"],
        [/\bweren't\b/g, "were not"],
        [/\bhaven't\b/g, "have not"],
        [/\bhasn't\b/g, "has not"],
        [/\bhadn't\b/g, "had not"],
        [/\bwouldn't\b/g, "would not"],
        [/\bcouldn't\b/g, "could not"],
        [/\bshouldn't\b/g, "should not"],
        [/\bmustn't\b/g, "must not"],
        [/\bit's\b/g, "it is"],
        [/\bthat's\b/g, "that is"],
        [/\bi'm\b/g, "i am"],
        [/\bi've\b/g, "i have"],
        [/\bi'd\b/g, "i would"],
        [/\bi'll\b/g, "i will"],
        [/\bthey're\b/g, "they are"],
        [/\bwe're\b/g, "we are"],
        [/\byou're\b/g, "you are"],
        [/\bain't\b/g, "is not"]
    ];

    // Standard Porter Stemmer implementation (1980)
    const step2list = {
        ational: "ate", tional: "tion", enci: "ence", anci: "ance",
        izer: "ize", bli: "ble", alli: "al", entli: "ent", eli: "e",
        ousli: "ous", ization: "ize", ation: "ate", ator: "ate",
        alism: "al", iveness: "ive", fulness: "ful", ousness: "ous",
        aliti: "al", iviti: "ive", biliti: "ble", logi: "log"
    };
    const step3list = {
        icate: "ic", ative: "", alize: "al", iciti: "ic",
        ical: "ic", ful: "", ness: ""
    };
    const c = "[^aeiou]";
    const v = "[aeiouy]";
    const C = c + "[^aeiouy]*";
    const V = v + "[aeiou]*";
    const mgr0 = "^(" + C + ")?" + V + C;
    const meq1 = "^(" + C + ")?" + V + C + "(" + V + ")?$";
    const mgr1 = "^(" + C + ")?" + V + C + V + C;
    const s_v = "^(" + C + ")?" + v;

    function porterStem(w) {
        if (w.length < 3 || w.startsWith("emoji_") || w.startsWith("__")) return w;
        let stem, suffix, firstch, re, re2, re3, re4;
        firstch = w.substr(0, 1);
        if (firstch === "y") w = firstch.toUpperCase() + w.substr(1);

        re = /^(.+?)(ss|i)es$/;
        re2 = /^(.+?)([^s])s$/;
        if (re.test(w)) w = w.replace(re, "$1$2");
        else if (re2.test(w)) w = w.replace(re2, "$1$2");

        re = /^(.+?)eed$/;
        re2 = /^(.+?)(ed|ing)$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            if (new RegExp(mgr0).test(fp[1])) w = w.replace(/.$/, "");
        } else if (re2.test(w)) {
            const fp = re2.exec(w);
            stem = fp[1];
            if (new RegExp(s_v).test(stem)) {
                w = stem;
                re3 = /(at|bl|iz)$/;
                re4 = new RegExp("([^aeiouylsz])\\1$");
                const re5 = new RegExp("^" + C + v + "[^aeiouwxy]$");
                if (re3.test(w)) w = w + "e";
                else if (re4.test(w)) w = w.replace(/.$/, "");
                else if (re5.test(w)) w = w + "e";
            }
        }

        re = /^(.+?)y$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            stem = fp[1];
            if (new RegExp(s_v).test(stem)) w = stem + "i";
        }

        re = /^(.+?)(ational|tional|enci|anci|izer|bli|alli|entli|eli|ousli|ization|ation|ator|alism|iveness|fulness|ousness|aliti|iviti|biliti|logi)$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            stem = fp[1];
            suffix = fp[2];
            if (new RegExp(mgr0).test(stem)) w = stem + step2list[suffix];
        }

        re = /^(.+?)(icate|ative|alize|iciti|ical|ful|ness)$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            stem = fp[1];
            suffix = fp[2];
            if (new RegExp(mgr0).test(stem)) w = stem + step3list[suffix];
        }

        re = /^(.+?)(al|ance|ence|er|ic|able|ible|ant|ement|ment|ent|ou|ism|ate|iti|ous|ive|ize)$/;
        re2 = /^(.+?)(s|t)(ion)$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            stem = fp[1];
            if (new RegExp(mgr1).test(stem)) w = stem;
        } else if (re2.test(w)) {
            const fp = re2.exec(w);
            stem = fp[1] + fp[2];
            if (new RegExp(mgr1).test(stem)) w = stem;
        }

        re = /^(.+?)e$/;
        if (re.test(w)) {
            const fp = re.exec(w);
            stem = fp[1];
            const reCheck = new RegExp("^" + C + v + "[^aeiouwxy]$");
            if (new RegExp(mgr1).test(stem) || (new RegExp(meq1).test(stem) && !reCheck.test(stem))) {
                w = stem;
            }
        }

        re = /ll$/;
        if (re.test(w) && new RegExp(mgr1).test(w)) w = w.replace(/.$/, "");
        if (firstch === "y") w = firstch.toLowerCase() + w.substr(1);
        return w;
    }

    const DEFAULT_CONFIG = {
        removeStopwords: true,
        useStemming: true,
        useNegation: true,
        useBigrams: true,
        sublinearTf: true,
        minDf: 2,
        maxFeatures: 2500
    };

    function cleanText(raw) {
        let s = String(raw || "");
        // Preserve emoticons/emojis as semantic cues before stripping punctuation
        s = s.replace(/:\)|:-\)|👍|😊|😍|🔥/g, " emoji_pos ");
        s = s.replace(/:\(|:-\(|😤|😡|👎|💔/g, " emoji_neg ");
        // Strip HTML tags and entities
        s = s.replace(/<[^>]*>/g, " ");
        s = s.replace(/&[a-z]+;/gi, " ");
        // Remove URLs
        s = s.replace(/https?:\/\/\S+|www\.\S+/gi, " ");
        // Lowercase
        s = s.toLowerCase();
        return s.replace(/\s+/g, " ").trim();
    }

    function expandContractions(text) {
        let s = text;
        for (const [pattern, replacement] of CONTRACTIONS) {
            s = s.replace(pattern, replacement);
        }
        return s;
    }

    function tokenizeWithBoundaries(expandedText) {
        // Keep clause boundaries (., !, ?, ;, —) to prevent negation bleeding across clauses
        const rawParts = expandedText.match(/[a-z_]+|[.!?;—]/g) || [];
        return rawParts;
    }

    function preprocessInspect(rawText, userConfig) {
        const cfg = Object.assign({}, DEFAULT_CONFIG, userConfig || {});
        const cleaned = cleanText(rawText);
        const expanded = expandContractions(cleaned);
        const rawTokensWithPunct = tokenizeWithBoundaries(expanded);
        const wordTokens = rawTokensWithPunct.filter(t => /^[a-z_]+$/.test(t) && t.length > 1);

        // Stopword removal + optional negation scope tagging (clause-bounded)
        const noStopwords = [];
        const stemmed = [];
        let negWindow = 0;

        for (let i = 0; i < rawTokensWithPunct.length; i++) {
            const tok = rawTokensWithPunct[i];
            if (!/^[a-z_]+$/.test(tok)) {
                negWindow = 0; // reset negation on clause punctuation
                continue;
            }
            if (tok.length <= 1) continue;

            if (NEGATION_CUES.has(tok)) {
                noStopwords.push(tok);
                const sTok = cfg.useStemming ? porterStem(tok) : tok;
                stemmed.push(sTok);
                if (cfg.useNegation) negWindow = 2;
                continue;
            }

            if (cfg.removeStopwords && STOPWORDS.has(tok)) {
                continue;
            }

            noStopwords.push(tok);
            let finalTok = cfg.useStemming ? porterStem(tok) : tok;
            if (cfg.useNegation && negWindow > 0) {
                finalTok = "NOT_" + finalTok;
                negWindow--;
            }
            stemmed.push(finalTok);
        }

        // N-grams (unigrams + bigrams)
        const ngrams = [...stemmed];
        if (cfg.useBigrams && stemmed.length >= 2) {
            for (let i = 0; i < stemmed.length - 1; i++) {
                ngrams.push(stemmed[i] + " " + stemmed[i + 1]);
            }
        }

        return {
            raw: String(rawText || ""),
            cleaned,
            expanded,
            tokens: wordTokens,
            noStopwords,
            stemmed,
            ngrams
        };
    }

    function preprocessToFeatures(rawText, userConfig) {
        return preprocessInspect(rawText, userConfig).ngrams;
    }

    class TfidfVectorizer {
        constructor(config) {
            this.config = Object.assign({}, DEFAULT_CONFIG, config || {});
            this.vocab = new Map();     // term -> index
            this.terms = [];            // index -> term
            this.idf = [];              // index -> idf weight
            this.docFreq = [];          // index -> df count
            this.numDocs = 0;
        }

        fit(texts) {
            this.numDocs = texts.length;
            const dfMap = new Map();
            const tokenizedDocs = texts.map(t => preprocessToFeatures(t, this.config));

            for (const docTokens of tokenizedDocs) {
                const seen = new Set(docTokens);
                for (const term of seen) {
                    dfMap.set(term, (dfMap.get(term) || 0) + 1);
                }
            }

            // Filter by minDf and sort by DF desc, keep maxFeatures
            const minDf = Math.max(1, this.config.minDf || 1);
            let entries = Array.from(dfMap.entries())
                .filter(([, df]) => df >= minDf)
                .sort((a, b) => b[1] - a[1]);

            if (this.config.maxFeatures && entries.length > this.config.maxFeatures) {
                entries = entries.slice(0, this.config.maxFeatures);
            }

            this.vocab.clear();
            this.terms = [];
            this.idf = [];
            this.docFreq = [];

            entries.forEach(([term, df], idx) => {
                this.vocab.set(term, idx);
                this.terms.push(term);
                this.docFreq.push(df);
                // Smooth IDF matching scikit-learn TfidfVectorizer(smooth_idf=True)
                this.idf.push(Math.log((1 + this.numDocs) / (1 + df)) + 1);
            });

            return tokenizedDocs;
        }

        transformTokenized(tokenizedDocs) {
            const vectors = new Array(tokenizedDocs.length);
            for (let d = 0; d < tokenizedDocs.length; d++) {
                const tfMap = new Map();
                for (const term of tokenizedDocs[d]) {
                    const idx = this.vocab.get(term);
                    if (idx !== undefined) {
                        tfMap.set(idx, (tfMap.get(idx) || 0) + 1);
                    }
                }
                const sparse = [];
                let normSq = 0;
                for (const [idx, rawTf] of tfMap.entries()) {
                    const tf = this.config.sublinearTf ? (1 + Math.log(rawTf)) : rawTf;
                    const val = tf * this.idf[idx];
                    sparse.push([idx, val]);
                    normSq += val * val;
                }
                const norm = Math.sqrt(normSq);
                if (norm > 0) {
                    for (let k = 0; k < sparse.length; k++) {
                        sparse[k][1] /= norm;
                    }
                }
                vectors[d] = sparse;
            }
            return vectors;
        }

        fitTransform(texts) {
            const tokenized = this.fit(texts);
            return this.transformTokenized(tokenized);
        }

        transform(texts) {
            const tokenized = texts.map(t => preprocessToFeatures(t, this.config));
            return this.transformTokenized(tokenized);
        }

        explainDocument(rawText) {
            const inspected = preprocessInspect(rawText, this.config);
            const tfMap = new Map();
            for (const term of inspected.ngrams) {
                const idx = this.vocab.get(term);
                if (idx !== undefined) {
                    tfMap.set(idx, (tfMap.get(idx) || 0) + 1);
                }
            }
            const items = [];
            let normSq = 0;
            for (const [idx, rawTf] of tfMap.entries()) {
                const tf = this.config.sublinearTf ? (1 + Math.log(rawTf)) : rawTf;
                const val = tf * this.idf[idx];
                items.push({ idx, term: this.terms[idx], rawTf, idf: this.idf[idx], rawWeight: val, tfidf: val });
                normSq += val * val;
            }
            const norm = Math.sqrt(normSq);
            if (norm > 0) {
                for (const it of items) it.tfidf = it.rawWeight / norm;
            }
            items.sort((a, b) => b.tfidf - a.tfidf);
            return { inspected, items };
        }
    }

    global.LexiPreprocessor = {
        DEFAULT_CONFIG,
        STOPWORDS,
        NEGATION_CUES,
        porterStem,
        cleanText,
        expandContractions,
        preprocessInspect,
        preprocessToFeatures,
        TfidfVectorizer
    };
})(window);
