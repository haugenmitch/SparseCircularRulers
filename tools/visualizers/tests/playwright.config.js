// Software WebGL so the 3D graph renders in headless Chromium without a GPU
module.exports = {
    testDir: '.',
    timeout: 120000,
    use: {
        viewport: { width: 1500, height: 900 },
        launchOptions: { args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader'] }
    }
};
