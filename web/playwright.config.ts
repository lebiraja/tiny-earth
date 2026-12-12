import { defineConfig, devices } from '@playwright/test'

declare const process: { env: Record<string, string | undefined> }

// WATCH_URL points at a page that is already running. Without it, Vite is started here.
const running = process.env.WATCH_URL

export default defineConfig({
  testDir: './e2e',
  timeout: 45_000,
  use: { baseURL: running ?? 'http://localhost:5173', trace: 'retain-on-failure' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } },
    { name: 'phone', use: { ...devices['Pixel 7'] } },
  ],
  webServer: running ? undefined : {
    command: 'npm run dev',
    url: 'http://localhost:5173',
    reuseExistingServer: true,
  },
})
