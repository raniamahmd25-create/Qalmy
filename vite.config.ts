import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    base: '/',
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname || process.cwd(), '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
    build: {
      chunkSizeWarningLimit: 1300,
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              { name: 'vendor-firebase', test: /node_modules[\\/]firebase/, priority: 20 },
              { name: 'vendor-pdf', test: /node_modules[\\/](pdfjs-dist|jspdf)/, priority: 20 },
              { name: 'vendor-office', test: /node_modules[\\/](mammoth|jszip)/, priority: 20 },
              { name: 'vendor-charts', test: /node_modules[\\/](recharts|d3-)/, priority: 20 },
              { name: 'vendor-icons', test: /node_modules[\\/]lucide-react/, priority: 15 },
              { name: 'vendor-react', test: /node_modules[\\/](react|react-dom|scheduler)/, priority: 15 },
            ],
          },
        },
      },
    },
  };
});
