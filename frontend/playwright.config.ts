import { defineConfig } from '@playwright/test'

const integration = process.env.P4_TEST_API
const output = integration ? 'dist/integration' : 'dist'

export default defineConfig({
  testDir: './e2e',
  use: { baseURL: 'http://localhost:5174', channel: process.env.PLAYWRIGHT_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined) },
  webServer: { command: `node node_modules/vite/bin/vite.js build --outDir ${output} && node node_modules/vite/bin/vite.js preview --outDir ${output} --host localhost --port 5174 --strictPort`, url: 'http://localhost:5174', reuseExistingServer: false },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } },
  ],
})
