// The analyzer page (index.html). Needs common.js. Shared verbatim with mitchellhaugen.com/tools/.
'use strict';

// Preset rulers (both complete and incomplete for demonstration)
const RULER_PRESETS = [
    { name: "[1, 2, 3] (L=6, k=3, complete)", seq: [1, 2, 3] },
    { name: "[1, 3, 2, 7] (L=13, k=4, complete)", seq: [1, 3, 2, 7] },
    { name: "[1, 3, 10, 2, 5] (L=21, k=5, complete)", seq: [1, 3, 10, 2, 5] },
    { name: "[1, 2, 5, 4, 6, 13] (L=31, k=6, complete)", seq: [1, 2, 5, 4, 6, 13] },
    { name: "[1, 2, 10, 19, 4, 7, 9, 5] (L=57, k=8, complete)", seq: [1, 2, 10, 19, 4, 7, 9, 5] },
    { name: "[1, 2, 6, 18, 22, 7, 5, 16, 4, 10] (L=91, k=10, complete)", seq: [1, 2, 6, 18, 22, 7, 5, 16, 4, 10] },
    { name: "[1, 1, 4, 13, 16, 8, 1, 11, 3, 7, 40, 1, 25] (L=131, k=13, complete)", seq: [1, 1, 4, 13, 16, 8, 1, 11, 3, 7, 40, 1, 25] },
    { name: "[1, 3, 8, 12, 7] (L=31, k=5, incomplete demo)", seq: [1, 3, 8, 12, 7] },
    { name: "[2, 2, 2] (L=6, k=3, incomplete demo)", seq: [2, 2, 2] }
];

const SVG_NS = "http://www.w3.org/2000/svg";
const IDLE_MESSAGE = `$ Idle. Hover cell, segment or graph node to inspect.`;

// Set up DOM elements
const rulerInput = document.getElementById('ruler-input');
const btnAnalyze = document.getElementById('btn-analyze');
const btnCanonicalize = document.getElementById('btn-canonicalize');
const btnShare = document.getElementById('btn-share');
const btnCopyLink = document.getElementById('btn-copy-link');
const linkGraph = document.getElementById('link-graph');
// The graph page's URL comes from the markup, so the page works wherever it is hosted
const graphUrl = linkGraph.getAttribute('href');
const errorAlert = document.getElementById('error-alert');
const errorText = document.getElementById('error-text');

const statLength = document.getElementById('stat-length');
const statSegments = document.getElementById('stat-segments');
const statLowerBound = document.getElementById('stat-lower-bound');
const statUpperBound = document.getElementById('stat-upper-bound');
const statKnownK = document.getElementById('stat-known-k');
const statKnownCount = document.getElementById('stat-known-count');

const statComplete = document.getElementById('stat-complete');
const statMinimal = document.getElementById('stat-minimal');

const terminalStatus = document.getElementById('terminal-status');
const lengthsContainer = document.getElementById('lengths-container');
const presetsContainer = document.getElementById('presets-container');

// SVG Elements
const svgTicks = document.getElementById('svg-ticks');
const svgSegmentArcs = document.getElementById('svg-segment-arcs');
const svgSectorDividers = document.getElementById('svg-sector-dividers');
const svgMarkLabels = document.getElementById('svg-mark-labels');
const svgHighlightOverlays = document.getElementById('svg-highlight-overlays');
const svgCenterValue = document.getElementById('svg-center-value');
const svgCenterSub = document.getElementById('svg-center-sub');

// Matrix table elements
const matrixHeaderRow = document.getElementById('matrix-header-row');
const matrixBody = document.getElementById('matrix-body');

// Exploration graph elements
const graphMinimalOnly = document.getElementById('graph-minimal-only');

// Current state
let currentRuler = [];
let currentL = 0;
let currentK = 0;
let prefix = [0]; // prefix sums over the ruler written out twice, so arcs can wrap
let distancePathsMap = new Map(); // Maps distance -> array of {start, count}
let graphShowAll = false; // whether the exploration graph lists every neighbor

// Initialize presets in UI
function loadPresets() {
    presetsContainer.innerHTML = '';
    RULER_PRESETS.forEach(preset => {
        const badge = document.createElement('span');
        badge.className = 'preset-badge';
        const split = preset.name.indexOf(' (');
        badge.textContent = preset.name.slice(0, split) + ' ';
        const details = document.createElement('span');
        details.className = 'dim';
        details.textContent = preset.name.slice(split + 1);
        badge.appendChild(details);
        badge.addEventListener('click', () => {
            rulerInput.value = preset.seq.join(', ');
            analyzeCurrentRuler();
        });
        presetsContainer.appendChild(badge);
    });
}

// Length of the arc of 'count' segments starting at segment 'start' (wrapping around)
function arcLength(start, count) {
    return prefix[start + count] - prefix[start];
}

// Run full analysis on the current input ruler
function analyzeCurrentRuler() {
    errorAlert.style.display = 'none';
    try {
        const parsed = parseRuler(rulerInput.value);
        currentRuler = parsed;
        currentK = parsed.length;
        currentL = parsed.reduce((sum, val) => sum + val, 0);

        prefix = [0];
        for (let i = 0; i < 2 * currentK; i++) {
            prefix.push(prefix[i] + currentRuler[i % currentK]);
        }

        // Every arc of 1..k segments, grouped by the distance it measures
        distancePathsMap.clear();
        for (let startIdx = 0; startIdx < currentK; startIdx++) {
            for (let count = 1; count <= currentK; count++) {
                const sum = arcLength(startIdx, count);
                if (!distancePathsMap.has(sum)) {
                    distancePathsMap.set(sum, []);
                }
                distancePathsMap.get(sum).push({ start: startIdx, count: count });
            }
        }

        graphShowAll = false;
        updateMetricsUI();
        renderSVGVisualizer();
        renderMatrixTable();
        renderLengthsGrid();
        renderOrbit();
        renderExplorationGraph();

        const rulerText = currentRuler.join(',');
        if (decodeURIComponent(location.hash.slice(1)) !== rulerText) {
            history.replaceState(null, '', `#${rulerText}`);
        }
        linkGraph.href = `${graphUrl}#find=${rulerText}`;

        setTerminalMessage(`$ Ruler [${currentRuler.join(', ')}] successfully analyzed. L=${currentL}, k=${currentK}.`);

    } catch (err) {
        showError(err.message);
        setTerminalMessage(`$ ERROR: Failed to analyze ruler. ${err.message}`);
    }
}

// Show parsing error alert
function showError(msg) {
    errorText.textContent = msg;
    errorAlert.style.display = 'block';
    errorAlert.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

// Set terminal emulator status line
function setTerminalMessage(msg) {
    terminalStatus.textContent = msg;
}

// Helper to check if ruler is complete
function checkCompleteness() {
    return isComplete(currentRuler);
}

// Update metrics and line items
function updateMetricsUI() {
    statLength.textContent = currentL;
    statSegments.textContent = currentK;

    const lb = lowerBound(currentL);
    const ub = upperBound(currentL);
    statLowerBound.textContent = lb;
    statUpperBound.textContent = ub;

    if (currentL <= KNOWN_MAX_LENGTH) {
        statKnownK.textContent = KNOWN_MIN_SEGMENTS[currentL];
        statKnownCount.textContent = KNOWN_SOLUTION_COUNTS[currentL].toLocaleString('en-US');
    } else {
        statKnownK.textContent = `unknown (L > ${KNOWN_MAX_LENGTH})`;
        statKnownCount.textContent = '-';
    }

    // Calculate Completeness
    const complete = checkCompleteness();
    if (complete) {
        statComplete.textContent = "YES";
        statComplete.className = "stat-value yes";
        statComplete.setAttribute('title', "All distances 1.." + (currentL - 1) + " are measurable");
    } else {
        statComplete.textContent = "NO";
        statComplete.className = "stat-value no";
        statComplete.setAttribute('title', "Some distances are missing");
    }

    // Set text label based on minimality
    const minimal = minimality(currentL, currentK, complete);
    if (minimal === "Yes") {
        statMinimal.textContent = "YES";
        statMinimal.className = "stat-value yes";
        statMinimal.setAttribute('title', "Achieves completeness with absolute minimum segments");
    } else if (minimal === "No") {
        const targetText = currentL <= KNOWN_MAX_LENGTH ? KNOWN_MIN_SEGMENTS[currentL] : '≤' + ub;
        statMinimal.textContent = "NO";
        statMinimal.className = "stat-value no";
        statMinimal.setAttribute('title', complete
            ? `Complete rulers exist with fewer segments, target is ${targetText}`
            : 'Only complete rulers can be minimal');
    } else {
        statMinimal.textContent = "MAYBE";
        statMinimal.className = "stat-value maybe";
        statMinimal.setAttribute('title', `k satisfies bounds: ${lb} ≤ k ≤ ${ub}`);
    }
}

function svgElement(tag, attributes) {
    const element = document.createElementNS(SVG_NS, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    return element;
}

// Angle on the dial of coordinate x, with 0 at north
function dialAngle(x) {
    return (2 * Math.PI * x) / currentL - Math.PI / 2;
}

// SVG path of an arc on the dial from coordinate 'from' covering 'dist' units
function dialArcPath(from, dist, radius) {
    const Cx = 200, Cy = 200;
    if (dist === currentL) {
        return `M ${Cx} ${Cy - radius} A ${radius} ${radius} 0 1 1 ${Cx} ${Cy + radius} A ${radius} ${radius} 0 1 1 ${Cx} ${Cy - radius}`;
    }
    const a0 = dialAngle(from), a1 = dialAngle(from + dist);
    const largeArc = dist > currentL / 2 ? 1 : 0;
    return `M ${Cx + radius * Math.cos(a0)} ${Cy + radius * Math.sin(a0)} A ${radius} ${radius} 0 ${largeArc} 1 ${Cx + radius * Math.cos(a1)} ${Cy + radius * Math.sin(a1)}`;
}

// Render Circular SVG dial representing ruler segment marks
function renderSVGVisualizer() {
    // Reset contents
    svgTicks.innerHTML = '';
    svgSegmentArcs.innerHTML = '';
    svgSectorDividers.innerHTML = '';
    svgMarkLabels.innerHTML = '';
    svgHighlightOverlays.innerHTML = '';

    // Set values inside the circle
    svgCenterValue.textContent = currentL;
    svgCenterSub.textContent = `${currentK} segments`;

    const Cx = 200;
    const Cy = 200;
    const R_dial = 130;

    // Marks (segment boundaries) as coordinates 0..L-1
    const marks = new Set(prefix.slice(0, currentK));

    // 1. Draw individual ticks around dial for all units 0..L-1
    for (let x = 0; x < currentL; x++) {
        const angle = dialAngle(x);
        const isMark = marks.has(x);
        const rStart = R_dial - (isMark ? 14 : 7);
        const tick = svgElement("line", {
            x1: Cx + rStart * Math.cos(angle),
            y1: Cy + rStart * Math.sin(angle),
            x2: Cx + R_dial * Math.cos(angle),
            y2: Cy + R_dial * Math.sin(angle),
            class: isMark ? "svg-tick-mark" : "svg-tick"
        });
        if (isMark) tick.setAttribute("id", `svg-tick-mark-${x}`);
        svgTicks.appendChild(tick);
    }

    // 2. Draw colorful segment arcs around the dial
    const arcColors = ['#7cb2f0', '#f08080', '#7fe97f', '#c792ea', '#f0e68c', '#80cbc4', '#ffb74d'];
    // Approximate width of one character of the 11px labels
    const charWidth = 6.8;
    let lastMarkLabelEnd = -Infinity;

    for (let i = 0; i < currentK; i++) {
        const segVal = currentRuler[i];
        const startVal = prefix[i];
        const endVal = prefix[i + 1];
        const startAngle = dialAngle(startVal);
        const midAngle = dialAngle(startVal + segVal / 2);

        const arcPath = svgElement("path", {
            d: dialArcPath(startVal, segVal, R_dial),
            class: "svg-segment-arc",
            stroke: arcColors[i % arcColors.length],
            id: `svg-segment-arc-${i}`
        });
        arcPath.addEventListener('mouseenter', () => {
            highlightMatrixPath(i, 1);
            setTerminalMessage(`$ Inspecting segment s${i}: length = ${segVal} (from coordinate ${startVal} to ${endVal % currentL})`);
        });
        arcPath.addEventListener('mouseleave', () => {
            clearTableHighlights();
            setTerminalMessage(IDLE_MESSAGE);
        });
        svgSegmentArcs.appendChild(arcPath);

        // 3. Draw dividing line (radial line) at marks
        svgSectorDividers.appendChild(svgElement("line", {
            x1: Cx + (R_dial - 25) * Math.cos(startAngle),
            y1: Cy + (R_dial - 25) * Math.sin(startAngle),
            x2: Cx + R_dial * Math.cos(startAngle),
            y2: Cy + R_dial * Math.sin(startAngle),
            class: "svg-sector-divider"
        }));

        // 4. Label inside the sector, shortened or left out when the sector is too narrow
        //    (hovering the segment still names it)
        const rLabel = R_dial - 22;
        const room = (2 * Math.PI * segVal / currentL) * rLabel;
        const label = [`s${i}:${segVal}`, `${segVal}`].find(text => text.length * charWidth + 4 <= room);
        if (label) {
            const textLabel = svgElement("text", {
                x: Cx + rLabel * Math.cos(midAngle),
                y: Cy + rLabel * Math.sin(midAngle),
                class: "svg-segment-label"
            });
            textLabel.textContent = label;
            svgSegmentArcs.appendChild(textLabel);
        }

        // 5. Outer mark coordinate labels, skipping those that would overlap the previous one
        //    or the label at 0
        const rMarkLabel = R_dial + 16;
        const position = (2 * Math.PI * startVal / currentL) * rMarkLabel;
        const halfWidth = (String(startVal).length * charWidth) / 2 + 2;
        const firstLabelHalfWidth = charWidth / 2 + 2;
        const circumference = 2 * Math.PI * rMarkLabel;
        if (i === 0 || (position - halfWidth >= lastMarkLabelEnd &&
            position + halfWidth <= circumference - firstLabelHalfWidth)) {
            lastMarkLabelEnd = position + halfWidth;
            const markText = svgElement("text", {
                x: Cx + rMarkLabel * Math.cos(startAngle),
                y: Cy + rMarkLabel * Math.sin(startAngle),
                class: "svg-mark-label",
                id: `svg-mark-label-${startVal}`
            });
            markText.textContent = startVal;
            svgMarkLabels.appendChild(markText);
        }
    }
}

// Draw an overlay over the arc of 'count' segments starting at segment 'startSegIdx'.
// Further overlays (several arcs measuring one distance) are drawn on inner rings.
function drawHighlightOverlay(startSegIdx, count) {
    const R_dial = 130;
    const layer = svgHighlightOverlays.childElementCount;
    const startMarkVal = prefix[startSegIdx];
    const dist = arcLength(startSegIdx, count);

    const overlay = svgElement("path", {
        d: dialArcPath(startMarkVal, dist, layer === 0 ? R_dial : R_dial - 6 - 11 * layer),
        class: layer === 0 ? "svg-highlight-overlay" : "svg-highlight-overlay inner"
    });
    svgHighlightOverlays.appendChild(overlay);

    // Highlight starting and ending tick marks and coordinate labels on the dial
    for (const coordinate of [startMarkVal, (startMarkVal + dist) % currentL]) {
        document.getElementById(`svg-tick-mark-${coordinate}`)?.classList.add('highlighted');
        document.getElementById(`svg-mark-label-${coordinate}`)?.classList.add('highlighted');
    }
}

function clearHighlightOverlay() {
    svgHighlightOverlays.innerHTML = '';
    document.querySelectorAll('.svg-tick-mark.highlighted, .svg-mark-label.highlighted')
        .forEach(element => element.classList.remove('highlighted'));
}

// Render achieved lengths grid cells (1 .. L)
function renderLengthsGrid() {
    lengthsContainer.innerHTML = '';

    for (let d = 1; d <= currentL; d++) {
        const pill = document.createElement('div');
        const paths = distancePathsMap.get(d) || [];
        const isAchieved = paths.length > 0;

        pill.className = `length-pill ${isAchieved ? 'achieved' : 'missing'}`;
        pill.textContent = `${isAchieved ? '✓' : '✗'} ${d}`;
        pill.setAttribute('id', `length-pill-${d}`);

        if (isAchieved) {
            const countText = document.createElement('span');
            countText.className = 'pill-count';
            countText.textContent = `×${paths.length}`;
            pill.appendChild(countText);

            const describe = p => `s${p.start}..s${(p.start + p.count - 1) % currentK}`;
            pill.setAttribute('title', `Length ${d} achieved by ${paths.length} arc(s):\n` +
                paths.map(p => ` - ${describe(p)} (${p.count} segment${p.count === 1 ? '' : 's'})`).join('\n'));

            pill.addEventListener('mouseenter', () => {
                highlightGridPaths(paths);
                setTerminalMessage(`$ Length ${d} achieved by: ` + paths.map(describe).join(' OR '));
            });

            pill.addEventListener('mouseleave', () => {
                clearTableHighlights();
                setTerminalMessage(IDLE_MESSAGE);
            });

        } else {
            pill.setAttribute('title', `Length ${d} is NOT measurable by any contiguous segments.`);

            pill.addEventListener('mouseenter', () => {
                setTerminalMessage(`$ UNMEASURABLE: Length ${d} cannot be formed by this ruler.`);
            });
            pill.addEventListener('mouseleave', () => {
                setTerminalMessage(IDLE_MESSAGE);
            });
        }

        lengthsContainer.appendChild(pill);
    }
}

// Highlight cells and dial arcs for every arc measuring one distance
function highlightGridPaths(paths) {
    clearTableHighlights();
    paths.forEach(p => {
        const cell = document.getElementById(`cell-${p.start}-${p.count}`);
        if (cell) cell.classList.add('cell-highlight');
        drawHighlightOverlay(p.start, p.count);
    });
}

// Highlight corresponding starting row and column segment count headers when hovering SVG
function highlightMatrixPath(startIdx, count) {
    clearTableHighlights();

    const cell = document.getElementById(`cell-${startIdx}-${count}`);
    if (cell) cell.classList.add('cell-highlight');

    const rowHeader = document.getElementById(`row-header-${startIdx}`);
    const colHeader = document.getElementById(`col-header-${count}`);
    if (rowHeader) rowHeader.classList.add('row-highlight');
    if (colHeader) colHeader.classList.add('col-highlight');

    drawHighlightOverlay(startIdx, count);
}

// Clear all highlighted styles across elements
function clearTableHighlights() {
    document.querySelectorAll('.cell-highlight').forEach(c => c.classList.remove('cell-highlight'));
    document.querySelectorAll('.col-highlight, .row-highlight').forEach(h => {
        h.classList.remove('col-highlight');
        h.classList.remove('row-highlight');
    });
    document.querySelectorAll('.length-pill.active-highlight').forEach(p => p.classList.remove('active-highlight'));
    clearHighlightOverlay();
}

// Render revamped transition table
// Rows = Starting segments s_0..s_(k-1) (first column)
// Columns = Number of segments 1..k-1 (across the top)
function renderMatrixTable() {
    matrixHeaderRow.innerHTML = '<th class="corner">Start \\ Count</th>';
    matrixBody.innerHTML = '';

    // 1. Calculate occurrence counts for repeat coloring (only for columns 1 to k-1)
    const countMap = new Map();
    for (let i = 0; i < currentK; i++) {
        for (let j = 1; j < currentK; j++) {
            const dist = arcLength(i, j);
            countMap.set(dist, (countMap.get(dist) || 0) + 1);
        }
    }

    // Pre-assign colors
    // The mch accents, then lighter tints of them
    const repeatColorsPalette = [
        '#f08080', '#7cb2f0', '#c792ea', '#f0e68c', '#ffb74d', '#80cbc4',
        '#f8c0c0', '#bcd8f8', '#e3c9f5', '#f8f3c6', '#ffdba6', '#c0e5e2'
    ];

    const repeatColorMap = new Map();
    let colorIdx = 0;
    countMap.forEach((count, dist) => {
        if (count > 1) {
            const col = colorIdx < repeatColorsPalette.length
                ? repeatColorsPalette[colorIdx]
                : `hsl(${(colorIdx * 137.5) % 360}, 80%, 75%)`;
            repeatColorMap.set(dist, col);
            colorIdx++;
        }
    });

    // 2. Build Column headers for count = 1 to k-1
    for (let j = 1; j < currentK; j++) {
        const th = document.createElement('th');
        th.id = `col-header-${j}`;
        th.innerHTML = `${j}<span class="cell-subtext">${j === 1 ? 'seg' : 'segs'}</span>`;
        matrixHeaderRow.appendChild(th);
    }

    // 3. Build rows for each starting segment s_i (i from 0 to k-1)
    for (let i = 0; i < currentK; i++) {
        const tr = document.createElement('tr');

        // Row header (first column)
        const thRow = document.createElement('th');
        thRow.id = `row-header-${i}`;
        thRow.innerHTML = `s${i}<span class="cell-subtext">(${currentRuler[i]})</span>`;
        tr.appendChild(thRow);

        // Row cells (columns representing count = 1..k-1)
        for (let j = 1; j < currentK; j++) {
            const td = document.createElement('td');
            td.id = `cell-${i}-${j}`;

            const dist = arcLength(i, j);
            const endIdx = (i + j - 1) % currentK;

            td.innerHTML = `${dist}<span class="cell-subtext">s${i}→s${endIdx}</span>`;

            // Apply unique/repeat styling
            const count = countMap.get(dist);
            if (count === 1) {
                td.classList.add('cell-unique');
            } else if (count > 1) {
                td.style.backgroundColor = repeatColorMap.get(dist);
                td.style.color = '#262626';
            }

            // Hover behavior
            td.addEventListener('mouseenter', () => {
                td.classList.add('cell-highlight');
                document.getElementById(`col-header-${j}`).classList.add('col-highlight');
                document.getElementById(`row-header-${i}`).classList.add('row-highlight');

                // Highlight SVG arc
                drawHighlightOverlay(i, j);

                // Highlight Grid Pill
                const pill = document.getElementById(`length-pill-${dist}`);
                if (pill) pill.classList.add('active-highlight');

                setTerminalMessage(`$ Distance from s${i} covering ${j} segment(s) is ${dist} units.`);
            });

            td.addEventListener('mouseleave', () => {
                clearTableHighlights();
                setTerminalMessage(IDLE_MESSAGE);
            });

            tr.appendChild(td);
        }

        matrixBody.appendChild(tr);
    }
}

// Rulers one edit away (every edit in forEachEdit), each with the edits that reach it
function getUniqueNeighbors(ruler) {
    const neighborsMap = new Map(); // canonical key -> { ruler, edits: [], mods: [] }
    const ownKey = canonicalKey(ruler);
    const allEdits = { add: true, split: true, subtract: true, merge: true, samesplit: true, samemerge: true };
    forEachEdit(ruler, allEdits, (candidate, edit, i, a) => {
        const key = canonicalKey(candidate);
        if (key === ownKey) return;
        if (!neighborsMap.has(key)) {
            neighborsMap.set(key, { ruler: canonicalForm(candidate), edits: [], mods: [] });
        }
        const entry = neighborsMap.get(key);
        const text = describeEdit(ruler, edit, i, a);
        if (!entry.edits.includes(edit)) entry.edits.push(edit);
        if (!entry.mods.includes(text)) entry.mods.push(text);
    });
    return Array.from(neighborsMap.values());
}

// List the rulers reached by multiplying the current ruler's marks by each unit of L, with the
// smallest (the orbit's representative) first
function renderOrbit() {
    const summary = document.getElementById('orbit-summary');
    const list = document.getElementById('orbit-members');
    const { members, fullSize } = multiplierOrbit(currentRuler);
    const ownKey = canonicalKey(currentRuler);
    const self = members.find(member => member.key === ownKey);
    const complete = isComplete(currentRuler);
    summary.textContent = `Multiplying every mark by a unit u of L (gcd(u, ${currentL}) = 1, u ≤ ${Math.floor(currentL / 2)}) ` +
        `${complete ? 'keeps the ruler complete' : 'gives rulers missing as many distances'}. ` +
        `This orbit has ${members.length} ruler${members.length === 1 ? '' : 's'} of a possible ${fullSize}` +
        (self.units.length > 1 ? `, because ×${self.units.slice(1).join(', ×')} map${self.units.length > 2 ? '' : 's'} this ruler to itself. ` : '. ') +
        `Its representative, the smallest, is [${members[0].ruler.join(', ')}].`;
    list.innerHTML = '';
    for (const member of members) {
        const badge = document.createElement('span');
        badge.className = 'preset-badge' + (member === self ? ' current' : '');
        badge.textContent = `[${member.ruler.join(', ')}] `;
        const details = document.createElement('span');
        details.className = 'dim';
        details.textContent = (member === self ? 'this ruler' : `×${member.units[0]}`) + (member === members[0] ? ', representative' : '');
        badge.appendChild(details);
        badge.addEventListener('click', () => {
            rulerInput.value = member.ruler.join(', ');
            analyzeCurrentRuler();
        });
        badge.addEventListener('mouseenter', () => setTerminalMessage(
            `$ ×${member.units.join(', ×')}: [${currentRuler.join(', ')}] → [${member.ruler.join(', ')}]`));
        badge.addEventListener('mouseleave', () => setTerminalMessage(IDLE_MESSAGE));
        list.appendChild(badge);
    }
}

// Draw one node box of the exploration graph; returns its group
function drawGraphNode(parent, x, y, text, width, height, rectClass, textClass) {
    const parentG = svgElement("g", { transform: `translate(${x}, ${y})` });
    const childG = svgElement("g", { class: "graph-node-group" });
    childG.appendChild(svgElement("rect", {
        x: -width / 2, y: -height / 2, width, height, rx: 4, class: rectClass
    }));
    const label = svgElement("text", { class: textClass });
    label.textContent = text;
    childG.appendChild(label);
    parentG.appendChild(childG);
    parent.appendChild(parentG);
    return childG;
}

// Render the complete rulers one edit away, in columns by length: L-1, L (around the
// current ruler), and L+1. Minimal rulers come first in each column.
function renderExplorationGraph() {
    const svg = document.getElementById('exploration-svg');
    const svgNodes = document.getElementById('graph-nodes');
    const svgLinks = document.getElementById('graph-links');
    svgNodes.innerHTML = '';
    svgLinks.innerHTML = '';

    const MAX_PER_COLUMN = graphShowAll ? Infinity : 24;
    const ROW_HEIGHT = 32;
    const CHAR_WIDTH = 7.2;
    const COLUMN_GAP = 90;
    const TOP = 44;

    const neighbors = getUniqueNeighbors(currentRuler)
        .filter(nb => isComplete(nb.ruler))
        .map(nb => {
            const L = nb.ruler.reduce((sum, v) => sum + v, 0);
            const k = nb.ruler.length;
            return { ...nb, L, k, minimal: minimality(L, k, true) === "Yes", text: `[${nb.ruler.join(',')}] L=${L}` };
        })
        .filter(nb => !graphMinimalOnly.checked || nb.minimal)
        .sort((a, b) => (b.minimal - a.minimal) || (a.k - b.k) || compareSequences(a.ruler, b.ruler));

    const centerText = `[${currentRuler.join(',')}] L=${currentL}`;
    const columns = [-1, 0, 1].map(delta => {
        const all = neighbors.filter(nb => nb.L - currentL === delta);
        const shown = all.slice(0, MAX_PER_COLUMN);
        const texts = shown.map(nb => nb.text).concat(delta === 0 ? [centerText] : []);
        return {
            delta, shown, hidden: all.length - shown.length,
            width: Math.max(130, ...texts.map(text => text.length * CHAR_WIDTH + 20))
        };
    });

    // The middle column holds the current ruler with its neighbors split above and below
    const middle = columns[1];
    const above = Math.ceil(middle.shown.length / 2);
    const rowsOf = column => column.shown.length + (column.hidden ? 1 : 0);
    const rows = Math.max(rowsOf(columns[0]), rowsOf(columns[2]), rowsOf(middle) + 1, 3);
    const width = columns.reduce((sum, column) => sum + column.width, 0) + COLUMN_GAP * 2 + 40;
    const height = TOP + rows * ROW_HEIGHT + 20;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', width);
    svg.setAttribute('height', height);

    let x = 20;
    for (const column of columns) {
        column.x = x + column.width / 2;
        x += column.width + COLUMN_GAP;
    }
    // Rows from the top at which each column starts, so that columns are centered vertically
    const offsetOf = column => (rows - rowsOf(column) - (column.delta === 0 ? 1 : 0)) / 2;
    const rowY = (column, row) => TOP + (offsetOf(column) + row) * ROW_HEIGHT + ROW_HEIGHT / 2;
    const Cx = middle.x;
    const Cy = rowY(middle, above);

    for (const column of columns) {
        const title = svgElement("text", { x: column.x, y: 22, class: "graph-column-title" });
        const count = column.shown.length + column.hidden;
        title.textContent = `L = ${currentL + column.delta} (${count} neighbor${count === 1 ? '' : 's'})`;
        svgNodes.appendChild(title);

        column.shown.forEach((nb, index) => {
            let row = index;
            if (column.delta === 0 && index >= above) row = index + 1; // skip the center row
            const ny = rowY(column, row);
            const nx = column.x;

            // Links curve out of the center node's sides to the L-1 and L+1 columns; links to
            // the middle column run along a spine left of it so they do not cross its nodes
            const nodeWidth = nb.text.length * CHAR_WIDTH + 16;
            const sx = Cx + (column.delta || -1) * (middle.width - 8) / 2;
            const ex = nx - (column.delta || 1) * nodeWidth / 2;
            const midX = (sx + ex) / 2;
            const spineX = Cx - middle.width / 2 - 12;
            const link = svgElement("path", {
                d: column.delta === 0
                    ? `M ${sx} ${Cy} H ${spineX} V ${ny} H ${ex}`
                    : `M ${sx} ${Cy} C ${midX} ${Cy}, ${midX} ${ny}, ${ex} ${ny}`,
                fill: "none",
                stroke: editColor(nb.edits[0]),
                class: "graph-link"
            });
            svgLinks.appendChild(link);

            const node = drawGraphNode(svgNodes, nx, ny, nb.text, nodeWidth, 26,
                `graph-node-rect ${nb.minimal ? 'complete-minimal' : 'complete-not-minimal'}`, "graph-node-text");

            node.addEventListener('mouseenter', () => {
                link.classList.add('highlighted');
                setTerminalMessage(`$ Neighbor: [${nb.ruler.join(', ')}] (L=${nb.L}, k=${nb.k}, Complete: Yes, Minimal: ${nb.minimal ? 'Yes' : 'No'}) via: ${nb.mods.join(' OR ')}`);
            });
            node.addEventListener('mouseleave', () => {
                link.classList.remove('highlighted');
                setTerminalMessage(IDLE_MESSAGE);
            });
            node.addEventListener('click', () => {
                rulerInput.value = nb.ruler.join(', ');
                analyzeCurrentRuler();
            });
        });

        if (column.hidden) {
            const more = svgElement("text", {
                x: column.x,
                y: rowY(column, column.shown.length + (column.delta === 0 ? 1 : 0)) + 4,
                class: "graph-more-text"
            });
            more.textContent = `+ ${column.hidden} more (show all)`;
            more.addEventListener('click', () => {
                graphShowAll = true;
                renderExplorationGraph();
            });
            svgNodes.appendChild(more);
        }
    }

    // Draw center node on top
    const centerNode = drawGraphNode(svgNodes, Cx, Cy, centerText, middle.width - 8, 32,
        "graph-node-rect current", "graph-node-text current");
    centerNode.addEventListener('mouseenter', () => {
        setTerminalMessage(`$ CURRENT RULER: [${currentRuler.join(', ')}] (L=${currentL}, k=${currentK})`
            + (neighbors.length ? '' : ' has no complete neighbors one edit away.'));
    });
    centerNode.addEventListener('mouseleave', () => {
        setTerminalMessage(IDLE_MESSAGE);
    });
}

// Canonicalize current ruler input and trigger analyze
function canonicalizeInput() {
    errorAlert.style.display = 'none';
    try {
        const parsed = parseRuler(rulerInput.value);
        const canonical = canonicalForm(parsed);
        rulerInput.value = canonical.join(', ');
        analyzeCurrentRuler();
        setTerminalMessage(`$ Ruler successfully canonicalized to [${canonical.join(', ')}].`);
    } catch (err) {
        showError(err.message);
        setTerminalMessage(`$ ERROR: Failed to canonicalize. ${err.message}`);
    }
}

// Generate ASCII table of the current ruler for plain text email
function generateASCIITable() {
    const n = currentK;
    if (n === 0) return '';

    let result = '';
    let headerRow = padString('Start \\ Count', 16);
    for (let i = 1; i < n; i++) {
        headerRow += padString(i.toString(), 9);
    }
    result += headerRow + '\n';
    result += '-'.repeat(16 + (n - 1) * 9) + '\n';

    for (let i = 0; i < n; i++) {
        let rowStr = padString(`s${i} (${currentRuler[i]})`, 16);
        for (let j = 1; j < n; j++) {
            rowStr += padString(arcLength(i, j).toString(), 9);
        }
        result += rowStr + '\n';
    }

    return result;
}

function padString(str, len) {
    if (str.length >= len) return str;
    return str + ' '.repeat(len - str.length);
}

// Draft pre-populated email to Mitchell Haugen (opens in a new tab)
function shareRulerByEmail() {
    const complete = checkCompleteness();
    const minimalityText = minimality(currentL, currentK, complete);

    const subject = `Sparse Circular Ruler Log: [${currentRuler.join(',')}] (L=${currentL}, k=${currentK})`;

    let body = `Hi Mitchell,\n\n`;
    body += `Here is a circular sparse ruler analysis from the web visualizer:\n\n`;
    body += `------------------------------------------------------------\n`;
    body += `RULER SEGMENTS:   [${currentRuler.join(', ')}]\n`;
    body += `TOTAL LENGTH (L): ${currentL}\n`;
    body += `SEGMENTS COUNT(k):${currentK}\n`;
    body += `IS COMPLETE:      ${complete ? 'Yes' : 'No'}\n`;
    body += `IS MINIMAL:       ${minimalityText}\n`;
    body += `------------------------------------------------------------\n\n`;

    body += `SEGMENT DISTANCE TRANSITION MATRIX:\n`;
    body += generateASCIITable();
    body += `\n`;
    body += `Shared from the Sparse Circular Ruler Visualizer.\n`;

    const mailtoUrl = `mailto:rulers@mitchellhaugen.com?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
    window.open(mailtoUrl, '_blank');
}

// Copy a link that opens this page on the current ruler
function copyRulerLink() {
    const url = location.href;
    navigator.clipboard.writeText(url)
        .then(() => setTerminalMessage(`$ Copied link: ${url}`))
        .catch(() => setTerminalMessage(`$ Could not copy automatically. Link: ${url}`));
}

// Fetch version from Cargo.toml when served over HTTP from the repository
// (this page is tools/visualizers/index.html; the markup opts in with data-cargo-toml)
async function loadVersion() {
    if (!document.getElementById('tool-version').hasAttribute('data-cargo-toml')) return;
    for (const path of ['../../Cargo.toml', '/Cargo.toml']) {
        try {
            const res = await fetch(path);
            if (res.ok && parseCargoToml(await res.text())) return;
        } catch {
            // Try the next path; keep the default version if none works
        }
    }
}

function parseCargoToml(text) {
    const packageSection = text.split(/\[\w+\]/).find(s => s.includes('name =') || s.includes('version ='));
    const match = packageSection?.match(/version\s*=\s*"([^"]+)"/);
    if (!match) return false;
    document.getElementById('tool-version').textContent = `v${match[1]}`;
    return true;
}

// Load the ruler named in the URL hash, such as index.html#1,2,3
function loadRulerFromHash() {
    const hash = decodeURIComponent(location.hash.slice(1));
    if (!/\d/.test(hash)) return false;
    rulerInput.value = hash.split(',').join(', ');
    return true;
}

// Attach event listeners
btnAnalyze.addEventListener('click', analyzeCurrentRuler);
btnCanonicalize.addEventListener('click', canonicalizeInput);
btnShare.addEventListener('click', shareRulerByEmail);
btnCopyLink.addEventListener('click', copyRulerLink);
graphMinimalOnly.addEventListener('change', renderExplorationGraph);

rulerInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        analyzeCurrentRuler();
    }
});

window.addEventListener('hashchange', () => {
    if (loadRulerFromHash()) analyzeCurrentRuler();
});

// Initial setup on load
window.addEventListener('load', () => {
    loadPresets();
    loadVersion();
    loadRulerFromHash();
    analyzeCurrentRuler();
});
