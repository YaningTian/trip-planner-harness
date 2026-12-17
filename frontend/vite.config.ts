import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { resolve } from 'path'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue()],
  build: {
    // The initial route is checked by scripts/check-bundle.mjs. Export and map
    // chunks are lazy and should not make the generic raw-chunk warning noisy.
    chunkSizeWarningLimit: 700
  },
  resolve: {
    alias: {
      '@': resolve(import.meta.dirname, 'src')
    }
  },
  server: {
    // 5173 is occupied by another user's Vite process on the shared host.
    // A fixed strict port prevents silently opening that unrelated application.
    port: Number(process.env.VITE_DEV_PORT || 5176),
    strictPort: true,
    proxy: {
      '/api': {
        target: process.env.VITE_PROXY_TARGET || 'http://localhost:8010',
        changeOrigin: true
      }
    }
  }
})

