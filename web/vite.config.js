// vite.config.js — the lab is a plain static Vite app rooted here in web/.
// store/ artifacts are served as /store/* through the web/public/store symlink
// (→ ../../store), so pipeline output appears without a copy step.
import { defineConfig } from 'vite';

export default defineConfig({
  root: '.',
  publicDir: 'public',
  server: { port: 5174, strictPort: true },
  preview: { port: 4174 },
  build: { target: 'esnext', chunkSizeWarningLimit: 1600 },
});
