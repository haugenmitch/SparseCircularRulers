// The 3D solution graph page (solution_graph.html). Needs common.js and the three.js import map.
// Shared verbatim with mitchellhaugen.com/tools/. A classic deferred script, not a module, so it
// also loads from file:// (dynamic import() still resolves through the import map).
'use strict';

const COLORS = EDIT_COLORS;
const LINK_TYPES = ['add', 'split', 'permutation'];
const LENGTH_SLICE_SPACING = 45;
// Ranges with more rulers than this ask before drawing
const CONFIRM_NODES = 60000;
// Larger graphs draw coarser spheres
const COARSE_NODES = 20000;
const NODE_REL_SIZE = 4;
const state = {
    packed: null,         // every ruler's segments as bytes, each ruler followed by a 0
    byLength: new Map(),  // length -> { ranges: [[start, end), ...] in packed, count }
    minLength: 1, maxLength: 1,
    nodes: [], byKey: new Map(), allKeys: new Set(), signatureGroups: new Map(),
    links: [], graph: null, selected: null, neighbors: new Set(), worker: null, pendingFind: null
};
const $ = id => document.getElementById(id);
// The analyzer page's URL comes from the markup, so the page works wherever it is hosted
const analyzerUrl = $('selection').dataset.analyzer;

const formatNumber = number => number.toLocaleString('en-US');
function setStatus(message, error = false) {
    $('status').textContent = `$ ${message}`;
    $('status').classList.toggle('error', error);
}

function showLoading(message) {
    $('loading').textContent = `$ ${message}`;
    $('loading').style.display = message ? 'flex' : 'none';
}

// Runs in a Web Worker, with canonicalOrder, canonicalKey and forEachEdit from common.js. Messages:
//   { type: 'parse', file }: streams a results JSON file and returns its rulers packed as bytes,
//     without parsing the file as one JSON value (the results files are ~600 MB).
//   { type: 'relations', packed, enabled, chain }: canonical keys of the packed rulers and the
//     links between them, as (source, target, type) index triples.
function graphWorker() {
    function relations({ packed, enabled, permutation, chain }) {
        const rulers = [], lengths = [], ordinals = [];
        const perLength = new Map();
        let start = 0, sum = 0;
        for (let i = 0; i < packed.length; i++) {
            if (packed[i]) { sum += packed[i]; continue; }
            rulers.push(packed.subarray(start, i));
            lengths.push(sum);
            const ordinal = (perLength.get(sum) || 0) + 1;
            perLength.set(sum, ordinal);
            ordinals.push(ordinal);
            start = i + 1;
            sum = 0;
        }
        const keys = rulers.map(canonicalKey);
        const index = new Map(keys.map((key, i) => [key, i]));
        const links = [];
        const seen = new Set();
        const link = (source, candidate, type) => {
            const target = index.get(canonicalKey(candidate));
            if (target === undefined || seen.has(target * 3 + type)) return;
            seen.add(target * 3 + type);
            links.push(source, target, type);
        };

        for (let r = 0; r < rulers.length; r++) {
            // Both edits make a ruler one longer; skip rulers whose L+1 is not shown
            if (!perLength.has(lengths[r] + 1)) continue;
            seen.clear();
            forEachEdit(Array.from(rulers[r]), enabled,
                (candidate, edit) => link(r, candidate, edit === 'add' ? 0 : 1));
        }

        if (permutation) {
            const groups = new Map();
            rulers.forEach((ruler, r) => {
                const signature = Array.from(ruler).sort((a, b) => a - b).join(',');
                if (!groups.has(signature)) groups.set(signature, []);
                groups.get(signature).push(r);
            });
            for (const group of groups.values()) {
                for (let i = 0; i < group.length; i++) {
                    if (chain) {
                        if (i + 1 < group.length) links.push(group[i], group[i + 1], 2);
                    } else {
                        for (let j = i + 1; j < group.length; j++) links.push(group[i], group[j], 2);
                    }
                }
            }
        }

        const result = {
            keys, lengths: Uint16Array.from(lengths), ordinals: Int32Array.from(ordinals),
            links: Int32Array.from(links)
        };
        self.postMessage({ type: 'relations', result }, [result.lengths.buffer, result.ordinals.buffer, result.links.buffer]);
    }

    async function parse({ file }) {
        let out = new Uint8Array(1 << 24), size = 0;
        const push = value => {
            if (size === out.length) {
                const grown = new Uint8Array(out.length * 2);
                grown.set(out);
                out = grown;
            }
            out[size++] = value;
        };
        const QUOTE = 34, OPEN = 91, CLOSE = 93, COMMA = 44, ZERO = 48, NINE = 57;
        let inString = false, key = '', lastKey = '';
        let completed = true, skipped = 0;
        let depth = 0, keep = false, number = 0, hasNumber = false, rulerLength = 0;
        let read = 0, lastReport = 0;
        const reader = file.stream().getReader();
        for (; ;) {
            const { done, value: chunk } = await reader.read();
            if (done) break;
            for (let i = 0; i < chunk.length; i++) {
                const c = chunk[i];
                if (inString) {
                    if (c === QUOTE) { inString = false; lastKey = key; }
                    else if (key.length < 32) key += String.fromCharCode(c);
                    continue;
                }
                if (depth > 0) {
                    // Inside a "rulers": [[...], ...] array
                    if (c >= ZERO && c <= NINE) {
                        number = number * 10 + c - ZERO;
                        hasNumber = true;
                        continue;
                    }
                    if (hasNumber && (c === COMMA || c === CLOSE)) {
                        if (number < 1 || number > 255) throw new Error(`segment ${number} is outside 1..255`);
                        if (keep) push(number);
                        rulerLength++;
                        number = 0;
                        hasNumber = false;
                    }
                    if (c === OPEN) depth++;
                    else if (c === CLOSE) {
                        if (depth === 2 && rulerLength) { if (keep) push(0); else skipped++; rulerLength = 0; }
                        depth--;
                    }
                    continue;
                }
                if (c === QUOTE) { inString = true; key = ''; }
                else if (c === OPEN && lastKey === 'rulers') {
                    depth = 1;
                    keep = completed;
                    completed = true;
                    lastKey = '';
                } else if (lastKey === 'completed' && (c === 116 || c === 102)) {
                    completed = c === 116; // 't' or 'f'
                    lastKey = '';
                } else if (c === COMMA || c === 123) lastKey = '';
            }
            read += chunk.length;
            if (read - lastReport > 32e6) {
                lastReport = read;
                self.postMessage({ type: 'progress', read, total: file.size });
            }
        }
        const packed = out.slice(0, size);
        self.postMessage({ type: 'parsed', packed, skipped }, [packed.buffer]);
    }

    self.onmessage = event => {
        const handlers = { parse, relations };
        Promise.resolve(handlers[event.data.type](event.data))
            .catch(error => self.postMessage({ type: 'error', message: error.message }));
    };
}

function startWorker(onMessage) {
    const shared = [canonicalOrder, canonicalKey, forEachEdit].map(f => f.toString()).join('\n');
    const blob = new Blob([`${shared}\n(${graphWorker.toString()})()`], { type: 'text/javascript' });
    const url = URL.createObjectURL(blob);
    const worker = new Worker(url);
    URL.revokeObjectURL(url);
    worker.onmessage = event => {
        if (event.data.type === 'error') {
            worker.terminate();
            showLoading('');
            setStatus(`Worker failed: ${event.data.message}`, true);
        } else onMessage(event.data, worker);
    };
    worker.onerror = event => {
        showLoading('');
        setStatus(`Worker failed: ${event.message}`, true);
    };
    return worker;
}

// Index packed rulers by length. Rulers of one length are usually stored together.
function setData(packed, source) {
    const byLength = new Map();
    let start = 0, sum = 0, total = 0;
    for (let i = 0; i < packed.length; i++) {
        if (packed[i]) { sum += packed[i]; continue; }
        if (!byLength.has(sum)) byLength.set(sum, { ranges: [], count: 0 });
        const entry = byLength.get(sum);
        const last = entry.ranges[entry.ranges.length - 1];
        if (last && last[1] === start) last[1] = i + 1;
        else entry.ranges.push([start, i + 1]);
        entry.count++;
        total++;
        start = i + 1;
        sum = 0;
    }
    if (!total) throw new Error('no rulers found');
    state.packed = packed;
    state.byLength = byLength;
    state.minLength = Math.min(...byLength.keys());
    state.maxLength = Math.max(...byLength.keys());
    for (const id of ['min-length', 'max-length']) {
        $(id).min = state.minLength;
        $(id).max = state.maxLength;
    }
    $('data-source').textContent = `${source}: ${formatNumber(total)} rulers, lengths ${state.minLength}..${state.maxLength}.`;
}

async function loadBundledData() {
    const encoded = $('bundled-ruler-data').textContent.trim();
    const compressed = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
    setData(new Uint8Array(await new Response(stream).arrayBuffer()), 'Bundled');
    $('min-length').value = state.minLength;
    $('max-length').value = Math.min(25, state.maxLength);
    buildGraph();
}

function loadFile(file) {
    if (state.worker) state.worker.terminate();
    showLoading(`READING ${file.name}...`);
    setStatus(`Reading ${file.name} in a background worker...`);
    state.worker = startWorker((message, worker) => {
        if (message.type === 'progress') {
            showLoading(`READING ${file.name}: ${Math.round(100 * message.read / message.total)}%`);
            return;
        }
        worker.terminate();
        state.worker = null;
        try {
            setData(message.packed, file.name);
        } catch (error) {
            showLoading('');
            setStatus(`Could not read ${file.name}: ${error.message}`, true);
            return;
        }
        if (message.skipped) {
            $('data-source').textContent += ` Skipped ${formatNumber(message.skipped)} rulers of unfinished lengths.`;
        }
        buildGraph();
    });
    state.worker.postMessage({ type: 'parse', file });
}

function readRange() {
    const clamp = value => Math.max(state.minLength, Math.min(state.maxLength, value));
    let min = clamp(Number($('min-length').value) || state.minLength);
    let max = clamp(Number($('max-length').value) || state.maxLength);
    if (min > max) [min, max] = [max, min];
    $('min-length').value = min;
    $('max-length').value = max;
    return { min, max };
}

function buildGraph() {
    if (!state.packed) return;
    const { min, max } = readRange();
    const entries = [];
    for (let length = min; length <= max; length++) {
        if (state.byLength.has(length)) entries.push(state.byLength.get(length));
    }
    const count = entries.reduce((sum, entry) => sum + entry.count, 0);
    if (count > CONFIRM_NODES && !confirm(`Lengths ${min}..${max} have ${formatNumber(count)} rulers. ` +
        'Graphs this large are slow to lay out and draw. Build anyway?')) {
        state.pendingFind = null;
        return;
    }
    const ranges = entries.flatMap(entry => entry.ranges);
    const packed = new Uint8Array(ranges.reduce((sum, [start, end]) => sum + end - start, 0));
    let offset = 0;
    for (const [start, end] of ranges) {
        packed.set(state.packed.subarray(start, end), offset);
        offset += end - start;
    }

    if (state.worker) state.worker.terminate();
    showLoading(`DERIVING RELATIONSHIPS FOR ${formatNumber(count)} NODES...`);
    setStatus('Computing canonical relationships in a background worker...');
    state.worker = startWorker((message, worker) => {
        worker.terminate();
        state.worker = null;
        finishGraph(message.result, min, max);
    });
    state.worker.postMessage({
        type: 'relations',
        packed,
        enabled: {
            add: $('show-add').checked,
            split: $('show-split').checked
        },
        permutation: $('show-permutation').checked,
        chain: $('permutation-mode').value === 'chain'
    }, [packed.buffer]);
}

// Components with union-find over node indices
function findComponents(count, links) {
    const parent = new Int32Array(count).map((_, i) => i);
    const root = i => {
        while (parent[i] !== i) i = parent[i] = parent[parent[i]];
        return i;
    };
    for (let i = 0; i < links.length; i += 3) parent[root(links[i])] = root(links[i + 1]);
    const roots = new Int32Array(count).map((_, i) => root(i));
    const sizes = new Map();
    for (const r of roots) sizes.set(r, (sizes.get(r) || 0) + 1);
    const ids = new Map();
    for (const r of roots) if (!ids.has(r)) ids.set(r, ids.size + 1);
    return { roots, sizes, ids };
}

async function finishGraph({ keys, lengths, ordinals, links }, min, max) {
    const centerLength = (min + max) / 2;
    const nodes = keys.map((key, i) => {
        const segments = key.split(',').map(Number);
        return {
            id: key, segments, length: lengths[i], segmentCount: segments.length, resultIndex: ordinals[i],
            signature: segments.slice().sort((a, b) => a - b).join(','),
            fy: -(lengths[i] - centerLength) * LENGTH_SLICE_SPACING,
            degree: 0, inDegree: 0, outDegree: 0, permutationDegree: 0, adjacent: []
        };
    });
    const linkCount = links.length / 3;
    for (let i = 0; i < links.length; i += 3) {
        const source = nodes[links[i]], target = nodes[links[i + 1]], type = LINK_TYPES[links[i + 2]];
        source.degree++;
        target.degree++;
        if (type === 'permutation') {
            source.permutationDegree++;
            target.permutationDegree++;
        } else {
            source.outDegree++;
            target.inDegree++;
        }
        source.adjacent.push({ node: target, type, direction: 'out', link: i / 3 });
        target.adjacent.push({ node: source, type, direction: 'in', link: i / 3 });
    }
    const { roots, sizes, ids } = findComponents(nodes.length, links);
    nodes.forEach((node, i) => {
        node.component = ids.get(roots[i]);
        node.componentSize = sizes.get(roots[i]);
    });
    const isolated = nodes.filter(node => node.degree === 0).length;
    let permutations = 0, maxDegree = 1;
    for (let i = 2; i < links.length; i += 3) if (links[i] === 2) permutations++;
    for (const node of nodes) maxDegree = Math.max(maxDegree, node.degree);

    state.allKeys = new Set(keys);
    state.nodes = $('hide-isolated').checked ? nodes.filter(node => node.degree > 0) : nodes;
    state.byKey = new Map(state.nodes.map(node => [node.id, node]));
    state.signatureGroups = new Map();
    for (const node of state.nodes) {
        if (!state.signatureGroups.has(node.signature)) state.signatureGroups.set(node.signature, []);
        state.signatureGroups.get(node.signature).push(node);
    }
    // Node indices of each link's ends in state.nodes, for drawing
    const nodeIndex = new Map(state.nodes.map((node, i) => [node.id, i]));
    state.linkEnds = new Int32Array(linkCount * 2);
    state.links = [];
    for (let i = 0; i < links.length; i += 3) {
        state.links.push({ source: keys[links[i]], target: keys[links[i + 1]], type: LINK_TYPES[links[i + 2]] });
        state.linkEnds[2 * (i / 3)] = nodeIndex.get(keys[links[i]]);
        state.linkEnds[2 * (i / 3) + 1] = nodeIndex.get(keys[links[i + 1]]);
    }
    // Same size as the library's spheres: radius = cbrt(value) * relative size
    for (const node of state.nodes) node.radius = Math.cbrt(1.7 + Math.min(5, Math.sqrt(node.degree))) * NODE_REL_SIZE;
    state.colorRange = { min, max, maxDegree };
    const previous = state.selected;
    state.selected = null;
    state.neighbors = new Set();
    $('selection').innerHTML = '<span class="empty">Click a node to inspect its ruler.</span>';

    $('stat-nodes').textContent = formatNumber(state.nodes.length) +
        (state.nodes.length < nodes.length ? ` of ${formatNumber(nodes.length)}` : '');
    $('stat-directed').textContent = formatNumber(links.length / 3 - permutations);
    $('stat-permutation').textContent = formatNumber(permutations);
    $('stat-components').textContent = formatNumber(ids.size);
    $('stat-isolated').textContent = formatNumber(isolated);

    const graph = await initializeGraph();
    if (!graph) {
        showLoading('');
        return;
    }
    const charge = graph.d3Force('charge');
    if (charge) charge.strength(state.nodes.length > 10000 ? -12 : -38);
    const linkForce = graph.d3Force('link');
    if (linkForce) linkForce.distance(link => link.type === 'permutation' ? 24 : 34);
    // Supplying graph data starts the simulation. Reheating it before the
    // library has initialized its new layout leaves the renderer with no
    // layout to tick and produces an empty viewport.
    graph.graphData({ nodes: state.nodes, links: state.links });
    createBatches();
    showLoading('');
    setStatus(`Graph ready: lengths ${min}..${max}, ${formatNumber(state.nodes.length)} nodes, ${formatNumber(state.links.length)} edges.`);

    // A ruler selected before the rebuild stays selected if it is still shown
    const kept = previous && state.byKey.get(previous.id);
    if (kept) selectNode(kept, false);

    if (state.pendingFind) {
        const { text, rebuild } = state.pendingFind;
        state.pendingFind = null;
        findRuler(text, rebuild);
    }
}

function mix(start, end, t) {
    return `rgb(${start.map((value, index) => Math.round(value + (end[index] - value) * t)).join(',')})`;
}

// The mch accents, then lighter tints of them
const SEGMENT_PALETTE = ['#7cb2f0', '#7fe97f', '#f0e68c', '#ffb74d', '#c792ea', '#80cbc4', '#f08080',
    '#bcd8f8', '#bff4bf', '#f8f3c6', '#ffdba6', '#e3c9f5', '#c0e5e2'];

function nodeColor(node) {
    if (state.selected && state.selected.id === node.id) return '#f08080';
    if (state.neighbors.has(node.id)) return '#e0e0e0';
    const { min, max, maxDegree } = state.colorRange;
    switch ($('color-mode').value) {
        case 'segments':
            return SEGMENT_PALETTE[node.segmentCount % SEGMENT_PALETTE.length];
        case 'component':
            return node.componentSize === 1 ? '#606060' : `hsl(${(node.component * 137.508) % 360}, 70%, 65%)`;
        case 'degree':
            return mix([96, 96, 96], [240, 230, 140], Math.log1p(node.degree) / Math.log1p(maxDegree));
        default:
            return mix([124, 178, 240], [127, 233, 127], max === min ? 0.5 : (node.length - min) / (max - min));
    }
}

// three.js and the graph library, loaded once from the import map; null when unavailable
const libraries = Promise.all([import('3d-force-graph'), import('three')])
    .then(([graphModule, THREE]) => ({ ForceGraph3D: graphModule.default, THREE }))
    .catch(() => null);
let THREE = null;

async function initializeGraph() {
    if (state.graph) return state.graph;
    const loaded = await libraries;
    if (!loaded) {
        setStatus('Could not load the 3D graph library. Check your network connection.', true);
        return null;
    }
    THREE = loaded.THREE;
    // The library lays the graph out; nodes and links are drawn by createBatches, so its own
    // per-node and per-link objects and its pointer picking are turned off
    state.graph = loaded.ForceGraph3D({ controlType: 'orbit' })($('graph'))
        .backgroundColor('#333333')
        .showNavInfo(false)
        .nodeVisibility(false)
        .linkVisibility(false)
        .enablePointerInteraction(false)
        .onEngineTick(updateBatches)
        .onEngineStop(updateBatches);

    state.graph.controls().enableDamping = true;
    state.graph.controls().dampingFactor = 0.08;
    // SPIN orbits the camera about the vertical axis, along which lengths are layered
    state.graph.controls().autoRotateSpeed = 0.6;
    setSpin($('spin').checked);
    resizeGraph();
    new ResizeObserver(resizeGraph).observe($('graph'));
    attachPointerHandlers(state.graph.renderer().domElement);
    return state.graph;
}

// Every node is one instance of a single sphere mesh and every link one segment of a single
// line set, so a frame costs a few draw calls instead of one per node and per link. The
// selected ruler's links are drawn again, fully opaque, on top.
function createBatches() {
    const scene = state.graph.scene();
    if (state.batches) {
        for (const object of [state.batches.nodes, state.batches.links, state.batches.selected]) {
            scene.remove(object);
            object.geometry.dispose();
            object.material.dispose();
        }
    }
    const count = state.nodes.length;
    const detail = count > COARSE_NODES ? 5 : 10;
    const nodes = new THREE.InstancedMesh(new THREE.SphereGeometry(1, detail, Math.ceil(detail * 0.75)),
        new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.85 }), Math.max(1, count));
    nodes.count = count;
    const links = new THREE.LineSegments(new THREE.BufferGeometry(),
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.34, depthWrite: false }));
    const selected = new THREE.LineSegments(new THREE.BufferGeometry(),
        new THREE.LineBasicMaterial({ vertexColors: true }));
    for (const object of [nodes, links, selected]) {
        object.frustumCulled = false;
        scene.add(object);
    }
    state.batches = { nodes, links, selected, matrix: new THREE.Matrix4(), color: new THREE.Color() };
    setLineSet(links, null);
    setLineSet(selected, []);
    colorNodes();
    updateBatches();
}

// Size the line set for the given link indices (null for every link) and set its colors
function setLineSet(line, linkIndices) {
    line.userData.linkIndices = linkIndices;
    const count = linkIndices ? linkIndices.length : state.linkEnds.length / 2;
    const positions = new Float32Array(count * 6), colors = new Float32Array(count * 6);
    const color = new THREE.Color();
    for (let j = 0; j < count; j++) {
        color.set(COLORS[state.links[linkIndices ? linkIndices[j] : j].type]);
        color.toArray(colors, j * 6);
        color.toArray(colors, j * 6 + 3);
    }
    line.geometry.dispose();
    line.geometry = new THREE.BufferGeometry();
    line.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    line.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

function writeLinePositions(line) {
    const linkIndices = line.userData.linkIndices;
    const positions = line.geometry.attributes.position.array;
    const count = positions.length / 6;
    for (let j = 0; j < count; j++) {
        const link = linkIndices ? linkIndices[j] : j;
        const a = state.nodes[state.linkEnds[2 * link]], b = state.nodes[state.linkEnds[2 * link + 1]];
        const o = j * 6;
        positions[o] = a.x || 0; positions[o + 1] = a.y || 0; positions[o + 2] = a.z || 0;
        positions[o + 3] = b.x || 0; positions[o + 4] = b.y || 0; positions[o + 5] = b.z || 0;
    }
    line.geometry.attributes.position.needsUpdate = true;
}

// Move the batched nodes and links to the layout's current positions
function updateBatches() {
    const batches = state.batches;
    if (!batches) return;
    const { matrix } = batches;
    state.nodes.forEach((node, i) => {
        matrix.makeScale(node.radius, node.radius, node.radius);
        matrix.setPosition(node.x || 0, node.y || 0, node.z || 0);
        batches.nodes.setMatrixAt(i, matrix);
    });
    batches.nodes.instanceMatrix.needsUpdate = true;
    writeLinePositions(batches.links);
    writeLinePositions(batches.selected);
}

function colorNodes() {
    const batches = state.batches;
    if (!batches) return;
    state.nodes.forEach((node, i) => batches.nodes.setColorAt(i, batches.color.set(nodeColor(node))));
    if (batches.nodes.instanceColor) batches.nodes.instanceColor.needsUpdate = true;
}

// The node whose sphere the pointer is over, nearest the camera, or null
function pickNode(event) {
    if (!state.batches) return null;
    const canvas = state.graph.renderer().domElement;
    const rect = canvas.getBoundingClientRect();
    const pointer = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1);
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(pointer, state.graph.camera());
    const ray = raycaster.ray, point = new THREE.Vector3(), offset = new THREE.Vector3();
    let best = null, bestDistance = Infinity;
    for (const node of state.nodes) {
        point.set(node.x || 0, node.y || 0, node.z || 0);
        const along = offset.subVectors(point, ray.origin).dot(ray.direction);
        if (along <= 0 || along >= bestDistance) continue;
        if (ray.distanceSqToPoint(point) <= node.radius * node.radius) {
            best = node;
            bestDistance = along;
        }
    }
    return best;
}

function attachPointerHandlers(canvas) {
    const tooltip = $('tooltip');
    let down = null, pending = null;
    canvas.addEventListener('pointerdown', event => {
        down = { x: event.clientX, y: event.clientY };
        // Keep keyboard shortcuts working after clicking a node
        $('graph').focus({ preventScroll: true });
    });
    canvas.addEventListener('pointerup', event => {
        const isClick = down && event.button === 0 && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 5;
        down = null;
        if (!isClick) return;
        const node = pickNode(event);
        if (node) selectNode(node);
        else $('graph').focus();
    });
    canvas.addEventListener('pointermove', event => {
        if (pending) { pending = event; return; }
        pending = event;
        requestAnimationFrame(() => {
            const latest = pending;
            pending = null;
            const node = latest.buttons ? null : pickNode(latest);
            canvas.style.cursor = node ? 'pointer' : '';
            if (!node) { tooltip.style.display = 'none'; return; }
            const area = $('graph').getBoundingClientRect();
            tooltip.innerHTML = `<b>[${escapeHtml(node.segments.join(', '))}]</b><br>` +
                `Length ${node.length} // ${node.segmentCount} segments<br>Degree ${node.degree}`;
            tooltip.style.left = `${latest.clientX - area.left + 14}px`;
            tooltip.style.top = `${latest.clientY - area.top + 14}px`;
            tooltip.style.display = 'block';
        });
    });
    canvas.addEventListener('pointerleave', () => { tooltip.style.display = 'none'; });
}

// Move the camera to show every node (replaces the library's zoomToFit, which looks at its
// own node objects and so sees none)
function resetView(duration = 800) {
    if (!state.graph || !state.nodes.length) return;
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (const node of state.nodes) {
        ['x', 'y', 'z'].forEach((axis, i) => {
            low[i] = Math.min(low[i], node[axis] || 0);
            high[i] = Math.max(high[i], node[axis] || 0);
        });
    }
    const center = { x: (low[0] + high[0]) / 2, y: (low[1] + high[1]) / 2, z: (low[2] + high[2]) / 2 };
    const camera = state.graph.camera();
    const extent = Math.max(high[0] - low[0], (high[1] - low[1]) * camera.aspect, 1) / 2;
    const distance = extent / Math.tan((camera.fov * Math.PI / 180) / 2) * 1.1 + (high[2] - low[2]) / 2 + 30;
    state.graph.cameraPosition({ x: center.x, y: center.y, z: center.z + distance }, center, duration);
}

function resizeGraph() {
    if (!state.graph) return;
    state.graph.width($('graph').clientWidth).height($('graph').clientHeight);
}

function chips(title, entries) {
    if (!entries.length) return '';
    const shown = entries.slice(0, 40);
    return `<div class="neighbor-group"><h3>${title} (${entries.length})</h3>` +
        shown.map(({ node, type }) => `<span class="neighbor-chip" data-id="${escapeHtml(node.id)}"
            style="--chip-color:${COLORS[type]}" title="${type}">[${escapeHtml(node.id)}]</span>`).join('') +
        (entries.length > shown.length ? `<span class="empty">+ ${entries.length - shown.length} more</span>` : '') +
        '</div>';
}

function selectNode(node, fly = true) {
    state.selected = node;
    state.neighbors = new Set(node.adjacent.map(entry => entry.node.id));
    const shorter = node.adjacent.filter(entry => entry.direction === 'in' && entry.type !== 'permutation');
    const longer = node.adjacent.filter(entry => entry.direction === 'out' && entry.type !== 'permutation');
    const sameSegments = (state.signatureGroups.get(node.signature) || [])
        .filter(other => other !== node).map(other => ({ node: other, type: 'permutation' }));
    $('selection').innerHTML = `
        <div class="segments">[${escapeHtml(node.segments.join(', '))}]</div>
        <div class="stat-row"><span>Total length</span><span>${node.length}</span></div>
        <div class="stat-row"><span>Segments</span><span>${node.segmentCount}</span></div>
        <div class="stat-row"><span>Result # at L=${node.length}</span><span>${node.resultIndex}</span></div>
        <div class="stat-row"><span>Incoming directed</span><span>${node.inDegree}</span></div>
        <div class="stat-row"><span>Outgoing directed</span><span>${node.outDegree}</span></div>
        <div class="stat-row"><span>Permutation neighbors</span><span>${node.permutationDegree}</span></div>
        <div class="stat-row"><span>Component</span><span>${node.component} (${formatNumber(node.componentSize)} node${node.componentSize === 1 ? "" : "s"})</span></div>
        ${chips(`FROM L=${node.length - 1}`, shorter)}
        ${chips(`TO L=${node.length + 1}`, longer)}
        ${chips('SAME SEGMENTS, OTHER ORDER', sameSegments)}
        <a class="btn secondary analyzer-link" href="${analyzerUrl}#${node.id}">open in analyzer</a>`;
    history.replaceState(null, '', `#find=${node.id}`);
    colorNodes();
    if (state.batches) {
        setLineSet(state.batches.selected, node.adjacent.map(entry => entry.link));
        writeLinePositions(state.batches.selected);
    }

    if (fly) flyTo(node);
}

function flyTo(node) {
    // Right after a build the layout has not placed the node yet; flying to an undefined
    // position would leave the camera at NaN and the view empty
    if (node.x === undefined) {
        setTimeout(() => { if (state.selected === node) flyTo(node); }, 200);
        return;
    }
    const distance = 300;
    const magnitude = Math.hypot(node.x || 0, node.y || 0, node.z || 0) || 1;
    state.graph.cameraPosition({
        x: node.x + distance * node.x / magnitude,
        y: node.y + distance * node.y / magnitude,
        z: node.z + distance * node.z / magnitude
    }, node, 700);
}

// Focus a ruler given as text such as '1,2,3'. When it is outside the visible lengths, the
// range moves to its length and neighbors (once).
function findRuler(text = $('search').value, allowRebuild = true) {
    const values = text.match(/\d+/g)?.map(Number);
    if (!values?.length || values.some(value => value < 1)) {
        setStatus('Enter positive segment lengths, for example: 1,2,3.', true);
        return;
    }
    const id = canonicalKey(values);
    const length = values.reduce((sum, value) => sum + value, 0);
    const node = state.byKey.get(id);
    if (node) {
        selectNode(node);
        setStatus(`Focused canonical ruler [${node.segments.join(', ')}].`);
        return;
    }
    const { min, max } = readRange();
    if (allowRebuild && state.byLength.has(length) && (length < min || length > max)) {
        $('min-length').value = Math.max(state.minLength, length - 1);
        $('max-length').value = Math.min(state.maxLength, length + 1);
        state.pendingFind = { text: id, rebuild: false };
        buildGraph();
        return;
    }
    if (state.allKeys.has(id)) {
        setStatus('Ruler is a solution but has no visible relation; clear "hide isolated" to show it.', true);
    } else if (length > state.maxLength) {
        setStatus(`No data beyond length ${state.maxLength}; use "load json" to graph longer rulers.`, true);
    } else {
        setStatus(`[${id}] is not a minimal complete ruler of length ${length}.`, true);
    }
}

function moveCamera(key) {
    if (!state.graph) return;
    const camera = state.graph.camera();
    const target = state.graph.controls().target;
    const offset = { x: camera.position.x - target.x, y: camera.position.y - target.y, z: camera.position.z - target.z };
    if (key === 'w' || key === 's') {
        const factor = key === 'w' ? 0.86 : 1.16;
        offset.x *= factor; offset.y *= factor; offset.z *= factor;
    } else if (key === 'a' || key === 'd') {
        const angle = key === 'a' ? 0.12 : -0.12;
        const x = offset.x * Math.cos(angle) - offset.z * Math.sin(angle);
        offset.z = offset.x * Math.sin(angle) + offset.z * Math.cos(angle);
        offset.x = x;
    } else if (key === 'q' || key === 'e') {
        offset.y += key === 'q' ? 18 : -18;
    } else return;
    state.graph.cameraPosition({ x: target.x + offset.x, y: target.y + offset.y, z: target.z + offset.z }, target, 180);
}

function moveRotationCenter(key) {
    if (!state.graph) return;
    const camera = state.graph.camera();
    const controls = state.graph.controls();
    const target = controls.target;
    const forward = {
        x: target.x - camera.position.x,
        y: target.y - camera.position.y,
        z: target.z - camera.position.z
    };
    const forwardLength = Math.hypot(forward.x, forward.y, forward.z) || 1;
    forward.x /= forwardLength;
    forward.y /= forwardLength;
    forward.z /= forwardLength;

    let right = { x: -forward.z, y: 0, z: forward.x };
    const rightLength = Math.hypot(right.x, right.z) || 1;
    right.x /= rightLength;
    right.z /= rightLength;
    const up = {
        x: right.y * forward.z - right.z * forward.y,
        y: right.z * forward.x - right.x * forward.z,
        z: right.x * forward.y - right.y * forward.x
    };

    const step = Math.max(12, Math.min(50, forwardLength * 0.06));
    const axes = {
        i: up,
        k: { x: -up.x, y: -up.y, z: -up.z },
        j: { x: -right.x, y: -right.y, z: -right.z },
        l: right,
        u: forward,
        o: { x: -forward.x, y: -forward.y, z: -forward.z }
    };
    const movement = axes[key];
    if (!movement) return;
    for (const axis of ['x', 'y', 'z']) {
        const delta = movement[axis] * step;
        camera.position[axis] += delta;
        target[axis] += delta;
    }
    controls.update();
}

// The graph rebuilds once the inputs have been still for a moment, so holding a key,
// clicking a spin box several times, or flipping a few checkboxes builds only once.
let buildTimer = null;
function scheduleBuild() {
    clearTimeout(buildTimer);
    buildTimer = setTimeout(buildGraph, 350);
}
for (const id of ['min-length', 'max-length']) {
    // change fires on spin box clicks and arrow keys, and on Enter or blur after typing
    $(id).addEventListener('change', scheduleBuild);
    $(id).addEventListener('keydown', event => {
        if (event.key === 'Enter') { clearTimeout(buildTimer); buildGraph(); }
    });
}
for (const id of ['show-add', 'show-split', 'show-permutation', 'permutation-mode', 'hide-isolated']) {
    $(id).addEventListener('change', scheduleBuild);
}
$('color-mode').addEventListener('change', colorNodes);
$('find').addEventListener('click', () => findRuler());
$('search').addEventListener('keydown', event => { if (event.key === 'Enter') findRuler(); });
$('selection').addEventListener('click', event => {
    const node = state.byKey.get(event.target.closest('.neighbor-chip')?.dataset.id);
    if (node) selectNode(node);
});
$('reset-view').addEventListener('click', () => resetView());
function setSpin(on) {
    $('spin').checked = on;
    if (state.graph) state.graph.controls().autoRotate = on;
}

// Move the minimum (which = 'min') or maximum length by delta. The inputs change at once;
// the graph rebuilds once the keys have been still for a moment (see scheduleBuild).
function stepRange(which, delta) {
    if (!state.packed) return;
    const { min, max } = readRange();
    let value = (which === 'min' ? min : max) + delta;
    value = Math.max(state.minLength, Math.min(state.maxLength, value));
    if (which === 'min') value = Math.min(value, max);
    else value = Math.max(value, min);
    $(which === 'min' ? 'min-length' : 'max-length').value = value;
    const next = readRange();
    setStatus(`Lengths ${next.min}..${next.max}...`);
    scheduleBuild();
}

$('spin').addEventListener('change', event => setSpin(event.target.checked));
$('graph').addEventListener('keydown', event => {
    if (event.code === 'BracketLeft' || event.code === 'BracketRight') {
        event.preventDefault();
        stepRange(event.shiftKey ? 'max' : 'min', event.code === 'BracketLeft' ? -1 : 1);
        return;
    }
    if (event.key.toLowerCase() === 'r' && !event.ctrlKey && !event.metaKey) {
        event.preventDefault();
        setSpin(!$('spin').checked);
        return;
    }
    const keyByCode = {
        ArrowLeft: 'a', ArrowRight: 'd', ArrowUp: 'w', ArrowDown: 's',
        Numpad4: 'a', Numpad6: 'd', Numpad8: 'w', Numpad2: 's',
        Numpad7: 'q', Numpad9: 'e', NumpadAdd: 'w', NumpadSubtract: 's'
    };
    const cameraKey = keyByCode[event.code] || event.key.toLowerCase();
    if ('wasdqe'.includes(cameraKey)) {
        event.preventDefault();
        moveCamera(cameraKey);
    } else if ('ijkluo'.includes(cameraKey)) {
        event.preventDefault();
        moveRotationCenter(cameraKey);
    }
});
$('choose-file').addEventListener('click', () => $('file-input').click());
$('file-input').addEventListener('change', event => {
    if (event.target.files[0]) loadFile(event.target.files[0]);
    event.target.value = '';
});

// A link such as solution_graph.html#find=1,2,3 focuses that ruler
const hashFind = decodeURIComponent(location.hash).match(/^#find=([\d,]+)$/)?.[1];
if (hashFind) {
    $('search').value = hashFind;
    state.pendingFind = { text: hashFind, rebuild: true };
}

loadBundledData()
    .catch(error => {
        showLoading('');
        setStatus(`Could not decode bundled ruler data (${error.message}).`, true);
    });
