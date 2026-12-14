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

export default defineConfig({
    plugins: [
        tailwindcss(),
        inlineCss(),
    ],
});
