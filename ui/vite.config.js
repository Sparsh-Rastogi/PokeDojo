import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const isDocs = mode === 'docs';
  return {
    base: './',
    plugins: [react()],
    build: {
      outDir: isDocs ? '../docs' : '../web/dist',
      // Never wipe docs/ because it holds engine.js, data/, and models/
      emptyOutDir: !isDocs,
      assetsDir: 'assets',
    },
    server: {
      port: 5173,
      proxy: {
        '/api': 'http://127.0.0.1:8000',
      },
    },
  };
});
