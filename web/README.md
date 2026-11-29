# Play Bulwark in the browser

A static site: the engine compiled to WebAssembly runs in a Web Worker in the visitor's browser; no server needed.

- `public/`: the site (`index.html`, `app.js`, `style.css`, `engine-worker.js`, `vendor/` board and rules libraries,
  `engine/` the built engine: `bulwark.js`, `bulwark.wasm`, `bulwark.data` = the n4x net).
- `build.sh`: rebuilds `public/engine/` with Emscripten (needed after engine or net changes).
- Levels: node budgets per move (20 .. 60000) with some random moves at levels 1-4; level 8 = 2 s per move.
- Speed: about 210k nodes/s in Chrome on the laptop (native 1 thread: about 560k), WebAssembly SIMD output kernel.

Deploy on Vercel: New Project -> import the GitHub repo -> Framework preset "Other" (Root Directory: leave as the repo root;
the top-level `vercel.json` points at `web/public`; or set it to `web`, which uses `web/vercel.json`) ->
Deploy (no build command; `vercel.json` serves `public/`). Every push to main redeploys.

Test locally: `cd web/public && python3 -m http.server 8765`, then open http://localhost:8765.
