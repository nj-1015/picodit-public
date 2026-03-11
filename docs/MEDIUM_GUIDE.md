# Embedding PicoDiT Visualizations in Medium

## Quick Links

- **Full interactive page**: https://nj-1015.github.io/picodit-public/
- **CodePen-ready files** (paste into CodePen, then embed on Medium):
  - `codepen/architecture.html` — Architecture Explorer with animated SVG block diagrams
  - `codepen/trajectory.html` — Trajectory Animation (PCA projections)
  - `codepen/step_explorer.html` — Step Count Explorer (compare outputs at different step counts)

## How to Embed on Medium

### Option 1: CodePen Embeds (Recommended for inline interactivity)

1. Go to [codepen.io/pen](https://codepen.io/pen/)
2. Copy the full content of a CodePen HTML file (e.g., `codepen/trajectory.html`) into the **HTML** panel
3. Save the pen
4. In your Medium draft, paste the CodePen URL on its own line (e.g., `https://codepen.io/yourname/pen/abcdef`)
5. Medium auto-embeds it as an interactive iframe

**Tips:**
- Each CodePen file is self-contained (CSS + HTML + JS in one file)
- They fetch data from `https://nj-1015.github.io/picodit-public/viz_data.json` — make sure GitHub Pages is live first
- The architecture CodePen is the largest (~330KB of animation data fetched)

### Option 2: GitHub Pages Link

For the full experience, link directly to the hosted page:

```
https://nj-1015.github.io/picodit-public/
```

In Medium, you can add this as a hyperlink or paste it on its own line for a preview card.

### Option 3: Static Screenshots + Link

For maximum compatibility:
1. Take screenshots of key visualizations
2. Add them as images in Medium
3. Add a caption: "Interactive version: [link]"

## Suggested Medium Article Structure

```
# Why Rectified Flow Beats Diffusion: A Visual Exploration

## 1. The Architecture
[Embed: architecture.html CodePen]
Brief text explaining PicoDiT's 1.3M param DiT architecture...

## 2. Trajectory Straightness
[Embed: trajectory.html CodePen]
Explain how rectified flow creates straighter trajectories...

## 3. Step Count Comparison
[Embed: step_explorer.html CodePen]
Show that RF achieves comparable quality in fewer steps...

## Full Interactive Explorer
For the complete experience with all sections:
→ https://nj-1015.github.io/picodit-public/
```

## Setup: Enable GitHub Pages

1. Push the `docs/` folder to the `main` branch of `nj-1015/picodit-public`
2. Go to repo Settings → Pages
3. Set Source: "Deploy from a branch"
4. Branch: `main`, folder: `/docs`
5. Save — site will be live at `https://nj-1015.github.io/picodit-public/`

## File Sizes

| File | Size | Notes |
|------|------|-------|
| `docs/index.html` | ~78 KB | Full page, fetches external JSON |
| `docs/viz_data.json` | ~726 KB | All visualization data |
| `codepen/architecture.html` | ~18 KB | Fetches viz_data.json at runtime |
| `codepen/trajectory.html` | ~5 KB | Fetches viz_data.json at runtime |
| `codepen/step_explorer.html` | ~4 KB | Fetches viz_data.json at runtime |
