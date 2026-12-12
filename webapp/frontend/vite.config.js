import { defineConfig } from 'vite';
import { resolve } from 'node:path';
import react from '@vitejs/plugin-react';

// The Python backend serves the production build from webapp/static.
// `npm run dev` proxies API calls to a running backend (`make serve`).
export default defineConfig({
  plugins: [react()],
  base: '/',
  build: {
    outDir: '../static',
    emptyOutDir: true,
    rollupOptions: { input: { main: resolve(import.meta.dirname, 'index.html'), gnn: resolve(import.meta.dirname, 'gnn.html') } },
  },
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8765' } },
});
