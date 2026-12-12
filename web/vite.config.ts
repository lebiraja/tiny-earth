import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// @types/node is not a dependency, and one variable does not need it.
declare const process: { env: Record<string, string | undefined> }

const target = process.env.EARTH_URL ?? 'http://localhost:8102'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target, changeOrigin: true },
      '/health': { target, changeOrigin: true },
      '/ws': { target, changeOrigin: true, ws: true },
    },
  },
  test: {
    environment: 'jsdom',
    include: ['tests/**/*.test.{ts,tsx}'],
    setupFiles: ['./tests/setup.ts'],
    restoreMocks: true,
  },
})
