# Documentation site

A [Docusaurus](https://docusaurus.io/) site that publishes the *Building a Transformer*
chapters as a searchable, navigable documentation website. The chapter markdown
files live at the repository root (so GitHub keeps rendering them); this folder
only contains the website scaffolding.

## How it works

`scripts/sync-docs.mjs` copies every `*.md` file from the repository root into
`website/docs/`. Docusaurus then renders that directory. The script runs
automatically before `npm start` and `npm run build`, so you should never need
to run it by hand. The `docs/` directory is git-ignored.

Features enabled:

- KaTeX math rendering (`$inline$` and `$$block$$`)
- Mermaid diagrams (` ```mermaid ` code fences)
- Full-text client-side search via the Docusaurus default theme
- Dark mode (default) with light mode toggle
- Sidebar ordered to match the curriculum (see `sidebars.js`)

## Local development

```bash
cd website
npm install        # first time only
npm start          # http://localhost:3000
```

## Production build

```bash
cd website
npm run build      # static site → website/build/
npm run serve      # preview the built site locally
```

The contents of `website/build/` can be deployed to any static host
(GitHub Pages, Netlify, Vercel, Cloudflare Pages, S3, etc.).

### Deploy to GitHub Pages

1. In `docusaurus.config.js`, set `url`, `baseUrl`, `organizationName`, and
   `projectName` to match your GitHub repo.
2. Run:

   ```bash
   GIT_USER=<your-github-username> npm run deploy
   ```

## Editing content

Edit the chapter markdown files at the **repository root**, not the copies
inside `website/docs/`. The copies are regenerated on every build.

To add a new chapter:

1. Create `chapter-XX-your-topic.md` at the repo root.
2. Add its filename (without the `.md` extension) to `sidebars.js`.
3. Run `npm start` — the new file is picked up automatically.
