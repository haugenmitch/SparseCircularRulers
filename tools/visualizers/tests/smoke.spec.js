// Smoke tests for index.html and solution_graph.html, opened from disk.
// Run: cd tools/visualizers/tests && npm install && npx playwright install chromium && npm test
// The 3D graph loads three.js from esm.sh, so these tests need network access.
const { test, expect } = require('@playwright/test');
const path = require('path');

const page = name => 'file://' + path.resolve(__dirname, '..', name);

test.beforeEach(async ({ page: p }) => {
    p.on('pageerror', error => { throw error; });
});

test('analyzer opens a ruler from the URL and checks it', async ({ page: p }) => {
    await p.goto(page('index.html') + '#1,1,4,13,16,8,1,11,3,7,40,1,25');
    await expect(p.locator('#stat-length')).toHaveText('131');
    await expect(p.locator('#stat-complete')).toHaveText('YES');
    await expect(p.locator('#stat-minimal')).toHaveText('YES');
    await expect(p.locator('#stat-known-count')).toHaveText('130');
    // Distance 26 is measured by two arcs: s11..s12 (1 + 25) and s12..s0 (25 + 1)
    await expect(p.locator('#length-pill-26 .pill-count')).toHaveText('×2');
});

test('analyzer rejects an incomplete ruler and lists neighbors', async ({ page: p }) => {
    await p.goto(page('index.html') + '#2,2,2');
    await expect(p.locator('#stat-complete')).toHaveText('NO');
    await expect(p.locator('#length-pill-1')).toHaveClass(/missing/);

    await p.goto(page('index.html') + '#1,3,2,7');
    await expect(p.locator('#stat-minimal')).toHaveText('YES');
    // [1,3,2,6] (L=12) is one subtract away; [1,2,3,1,7] (L=14) one split away
    const nodes = p.locator('#graph-nodes .graph-node-text');
    await expect(nodes.filter({ hasText: '[1,3,2,6] L=12' })).toHaveCount(1);
    await expect(nodes.filter({ hasText: '[1,2,3,1,7] L=14' })).toHaveCount(1);

    // Its orbit: the representative [1,2,6,4] (×2 from it) and itself
    await expect(p.locator('#orbit-members .preset-badge')).toHaveText(
        ['[1, 2, 6, 4] ×2, representative', '[1, 3, 2, 7] this ruler']);
    await expect(p.locator('#orbit-summary')).toContainText('2 rulers of a possible 6, because ×3, ×4 map this ruler to itself');
    await p.locator('#orbit-members .preset-badge').first().click();
    await expect(p.locator('#ruler-input')).toHaveValue('1, 2, 6, 4');
});

test('solution graph builds the expected relations', async ({ page: p }) => {
    await p.goto(page('solution_graph.html'));
    await expect(p.locator('#status')).toContainText('Graph ready', { timeout: 60000 });
    // The bundle holds one ruler per orbit; the page generates the others
    await expect(p.locator('#data-source')).toHaveText('Bundled: 371,892 rulers, lengths 1..79.');
    // Lengths 1..25, counted independently from the solver results, whose orbits list the same
    // 182 representatives. Permutation groups and orbits are stars around their smallest ruler,
    // one link per other member; orbit links join all but one of the 58 components the edits leave.
    await expect(p.locator('#stat-nodes')).toHaveText('841');
    await expect(p.locator('#stat-orbits')).toHaveText('182');
    await expect(p.locator('#stat-directed')).toHaveText('607');
    await expect(p.locator('#stat-permutation')).toHaveText('519');
    await expect(p.locator('#stat-orbit-links')).toHaveText('659');
    await expect(p.locator('#stat-components')).toHaveText('2');
    await expect(p.locator('#stat-isolated')).toHaveText('0');

    await p.check('#show-move');
    await expect(p.locator('#stat-move')).toHaveText('5,360', { timeout: 60000 });
    await p.uncheck('#show-move');

    // Collapsed, each orbit is one node and links between two orbits merge
    await p.check('#collapse-orbits');
    await expect(p.locator('#stat-nodes')).toHaveText('182', { timeout: 60000 });
    await expect(p.locator('#stat-directed')).toHaveText('462');
    await expect(p.locator('#stat-permutation')).toHaveText('383');
    await expect(p.locator('#stat-orbit-links')).toHaveText('0');
    await expect(p.locator('#stat-components')).toHaveText('2');
});

test('solution graph shows a ruler\'s orbit, and collapses it to its representative', async ({ page: p }) => {
    // At L = 13, [1,2,6,4] times 2 is [1,3,2,7]; ×3 and ×4 (= -9) fix both
    await p.goto(page('solution_graph.html') + '#find=1,3,2,7');
    await expect(p.locator('#status')).toContainText('Focused canonical ruler [1, 3, 2, 7]', { timeout: 60000 });
    const row = label => p.locator('#selection .stat-row', { hasText: label }).locator('span').last();
    await expect(row('Rulers in orbit')).toHaveText('2 of 6');
    await expect(row('Fixed by')).toHaveText('×3 ×4');
    await expect(row('Orbit representative')).toHaveText('[1,2,6,4]');
    await expect(p.locator('#selection .neighbor-group', { hasText: 'SAME ORBIT' }).locator('.neighbor-chip'))
        .toHaveText(['[1,2,6,4] ×2']);

    // Deselect clears the inspector and the URL
    await p.click('#deselect');
    await expect(p.locator('#selection')).toHaveText('Click a node to inspect its ruler.');
    expect(new URL(p.url()).hash).toBe('');

    await p.check('#collapse-orbits');
    await expect(p.locator('#status')).toContainText('Graph ready', { timeout: 60000 });
    await p.fill('#search', '1,3,2,7');
    await p.click('#find');
    await expect(p.locator('#status')).toContainText('Focused the orbit of [1, 3, 2, 7], shown as [1, 2, 6, 4]');
    await expect(p.locator('#selection .segments')).toHaveText('[1, 2, 6, 4]');
});

test('solution graph focuses a ruler from the URL, outside the initial lengths', async ({ page: p }) => {
    await p.goto(page('solution_graph.html') + '#find=1,2,5,4,6,13');
    await expect(p.locator('#status')).toContainText('Focused canonical ruler [1, 2, 5, 4, 6, 13]', { timeout: 60000 });
    await expect(p.locator('#min-length')).toHaveValue('30');
    await expect(p.locator('#max-length')).toHaveValue('32');
    await expect(p.locator('#selection .neighbor-group', { hasText: 'TO L=32' }).locator('.neighbor-chip'))
        .toHaveText(['[1,2,5,4,6,1,13]']);
    await expect(p.locator('#selection .neighbor-group', { hasText: 'FROM L=30' })).toHaveCount(0);
    // Selecting right after a build once flew the camera to NaN and left the view blank:
    // count screenshot pixels that differ from the background
    await p.waitForTimeout(2000);
    const shot = (await p.locator('#graph').screenshot()).toString('base64');
    const drawn = await p.evaluate(async data => {
        const image = new Image();
        image.src = 'data:image/png;base64,' + data;
        await image.decode();
        const canvas = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height });
        const context = canvas.getContext('2d');
        context.drawImage(image, 0, 0);
        const pixels = context.getImageData(0, 0, image.width, image.height).data;
        let count = 0;
        for (let i = 0; i < pixels.length; i += 4) {
            if (Math.abs(pixels[i] - 51) + Math.abs(pixels[i + 1] - 51) + Math.abs(pixels[i + 2] - 51) > 30) count++;
        }
        return count / (pixels.length / 4);
    }, shot);
    expect(drawn).toBeGreaterThan(0.01);
});

test('solution graph keys step the lengths and toggle spin', async ({ page: p }) => {
    await p.goto(page('solution_graph.html'));
    await expect(p.locator('#status')).toContainText('Graph ready', { timeout: 60000 });
    await p.locator('#graph').focus();
    // ] ] raise the minimum twice; Shift+[ lowers the maximum once; one rebuild for all three
    await p.keyboard.press(']');
    await p.keyboard.press(']');
    await p.keyboard.press('Shift+BracketLeft');
    await expect(p.locator('#min-length')).toHaveValue('3');
    await expect(p.locator('#max-length')).toHaveValue('24');
    await expect(p.locator('#status')).toContainText('Graph ready: lengths 3..24', { timeout: 60000 });
    // The minimum never passes the maximum
    for (let i = 0; i < 30; i++) await p.keyboard.press(']');
    await expect(p.locator('#min-length')).toHaveValue('24');
    await expect(p.locator('#status')).toContainText('Graph ready: lengths 24..24', { timeout: 60000 });

    // R turns the slow spin on: once the layout has settled the view is still, and with spin
    // on it keeps changing without input
    const shot = async () => (await p.locator('#graph').screenshot()).toString('base64');
    await expect.poll(async () => {
        const first = await shot();
        await p.waitForTimeout(500);
        return first === await shot();
    }, { timeout: 30000 }).toBe(true);
    await p.keyboard.press('r');
    await expect(p.locator('#spin')).toBeChecked();
    const before = await shot();
    await p.waitForTimeout(1000);
    expect(await shot()).not.toBe(before);
    await p.keyboard.press('r');
    await expect(p.locator('#spin')).not.toBeChecked();
});

test('solution graph rebuilds on input changes and collapses the inspector', async ({ page: p }) => {
    await p.goto(page('solution_graph.html'));
    await expect(p.locator('#status')).toContainText('Graph ready: lengths 1..25', { timeout: 60000 });
    // No build button: changing an input rebuilds on its own
    await p.fill('#max-length', '20');
    await p.locator('#max-length').press('Tab');
    await expect(p.locator('#status')).toContainText('Graph ready: lengths 1..20', { timeout: 60000 });
    await p.uncheck('#show-permutation');
    await expect(p.locator('#stat-permutation')).toHaveText('0', { timeout: 60000 });

    // The inspector collapses, and stays collapsed after a reload
    await p.click('.inspector-toggle');
    await expect(p.locator('#inspector-body')).toBeHidden();
    await expect(p.locator('.inspector-toggle')).toHaveText('[+] inspector');
    await p.reload();
    await expect(p.locator('#inspector-body')).toBeHidden();
    await p.click('.inspector-toggle');
    await expect(p.locator('#inspector-body')).toBeVisible();
});

test('solution graph asks once about a large range, and saves a screenshot', async ({ page: p }) => {
    await p.goto(page('solution_graph.html'));
    await expect(p.locator('#status')).toContainText('Graph ready', { timeout: 60000 });
    // Enter in a length box, then the change event when it loses focus, asked twice
    let prompts = 0;
    p.on('dialog', dialog => { prompts++; dialog.dismiss(); });
    await p.fill('#max-length', '79');
    await p.locator('#max-length').press('Enter');
    await p.locator('#max-length').press('Tab');
    await p.waitForTimeout(1000);
    expect(prompts).toBe(1);
    // Asking again on purpose asks again
    await p.locator('#max-length').press('Enter');
    expect(prompts).toBe(2);

    const [download] = await Promise.all([p.waitForEvent('download'), p.click('#screenshot')]);
    expect(download.suggestedFilename()).toBe('ruler-graph-L1-25.png');
});
