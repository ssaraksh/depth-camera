Depth Camera (web app for iPhone Safari)

Files: index.html, style.css, app.js (UI, camera, AI, viewer, export), heic.js (HEIC auxiliary depth item), jpeg.js (iPhone Portrait JPEG MPF depth image), sw.js, manifest.json, icon.png.

Depth sources:
- Embedded: original Portrait HEIC (Save to Files, then pick it in the app). Decoded through Safari, so 8-bit disparity, relative, not metric.
- AI: Depth Anything V2 small via transformers.js, runs on device. Relative inverse depth.
Safari has no access to LiDAR/TrueDepth, so live camera shots always use AI depth.

Exports: JPEG photo, 16-bit PNG depth, float EXR depth, PNG of the current view.
Run locally: python -m http.server 8765, open http://localhost:8765
