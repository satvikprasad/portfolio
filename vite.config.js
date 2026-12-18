import { existsSync, statSync } from 'node:fs';
import { join } from 'node:path';

import { defineConfig } from 'vite';
import tailwindcss from '@tailwindcss/vite';

// The stylesheet is ~3 KB compressed, so put it in the page and save a
// render-blocking request.
function inlineCss() {
    return {
        name: 'inline-css',
        apply: 'build',
        enforce: 'post',
        generateBundle(_, bundle) {
            for (const file of Object.values(bundle)) {
                if (!file.fileName.endsWith('.html')) continue;
                file.source = file.source.replace(
                    /<link rel="stylesheet"[^>]*href="\/([^"]+\.css)"[^>]*>/g,
                    (tag, name) => {
                        const css = bundle[name];
                        if (!css) return tag;
                        delete bundle[name];
                        return `<style>${String(css.source).trim()}</style>`;
                    },
                );
            }
        },
    };
}

// Serve pages the way Cloudflare does: /a/b is a/b.html and /a/ is a/index.html.
function cleanUrls() {
    const serve = (dir) => (req, res, next) => {
        const [path, query] = req.url.split('?');
        const file = join(dir, decodeURIComponent(path));
        const suffix = query ? `?${query}` : '';

        if (path !== '/' && !path.endsWith('/') && existsSync(`${file}.html`)) {
            req.url = `${path}.html${suffix}`;
        } else if (path !== '/' && existsSync(join(file, 'index.html')) && statSync(file).isDirectory()) {
            if (!path.endsWith('/')) {
                res.writeHead(307, { Location: `${path}/${suffix}` });
                return res.end();
            }
            req.url = `${path}index.html${suffix}`;
        }
        next();
    };

    return {
        name: 'clean-urls',
        configureServer: (server) => void server.middlewares.use(serve(server.config.publicDir)),
        configurePreviewServer: (server) => void server.middlewares.use(serve(server.config.build.outDir)),
    };
}

export default defineConfig({
    appType: 'mpa', // unknown addresses are a 404, not the home page
    plugins: [
        tailwindcss(),
        inlineCss(),
        cleanUrls(),
    ],
});
