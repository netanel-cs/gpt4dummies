// @ts-check
// Docusaurus config for the "Building a Transformer" tutorial.
// Reads the markdown chapters from the parent repository directory.

import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'Building a Transformer',
  tagline: 'The Complete Guide from Paper to Production',
  favicon: 'img/favicon.ico',

  future: {
    v4: true,
  },

  url: 'https://your-docusaurus-site.example.com',
  baseUrl: '/',

  organizationName: 'rimomcosta',
  projectName: 'building-a-transformer',

  onBrokenLinks: 'warn',

  markdown: {
    mermaid: true,
    format: 'md',
    hooks: {
      onBrokenMarkdownLinks: 'warn',
    },
  },
  themes: ['@docusaurus/theme-mermaid'],

  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          // Markdown chapters live at the repo root; they are exposed
          // here through symlinks created by the "sync-docs" script.
          path: 'docs',
          routeBasePath: '/',
          sidebarPath: './sidebars.js',
          include: ['*.md'],
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
          // Keep file names as document ids (do not strip leading "00-" etc.)
          numberPrefixParser: false,
          editUrl: undefined,
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      }),
    ],
  ],

  stylesheets: [
    {
      href: 'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css',
      type: 'text/css',
      integrity:
        'sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV',
      crossorigin: 'anonymous',
    },
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      image: 'img/docusaurus-social-card.jpg',
      colorMode: {
        defaultMode: 'dark',
        respectPrefersColorScheme: true,
      },
      docs: {
        sidebar: {
          hideable: true,
          autoCollapseCategories: true,
        },
      },
      navbar: {
        title: 'Building a Transformer',
        logo: {
          alt: 'Logo',
          src: 'img/logo.svg',
        },
        items: [
          {
            type: 'docSidebar',
            sidebarId: 'tutorialSidebar',
            position: 'left',
            label: 'Tutorial',
          },
          {
            href: 'https://github.com/rimomcosta/building-a-transformer',
            label: 'GitHub',
            position: 'right',
          },
        ],
      },
      footer: {
        style: 'dark',
        links: [
          {
            title: 'Course',
            items: [
              {label: 'What Are Transformers?', to: '/chapter-00-what-are-transformers'},
              {label: 'The Complete Pipeline', to: '/chapter-01-the-complete-pipeline'},
              {label: 'Putting It All Together', to: '/chapter-18-putting-it-all-together'},
            ],
          },
          {
            title: 'Reference',
            items: [
              {label: 'Math Symbols', to: '/appendix-math-symbols-quick-reference'},
              {label: 'Quick Quizzes', to: '/chapter-21-quick-quizzes'},
              {label: 'Going Further', to: '/chapter-22-going-further'},
            ],
          },
          {
            title: 'More',
            items: [
              {
                label: 'GitHub',
                href: 'https://github.com/rimomcosta/building-a-transformer',
              },
            ],
          },
        ],
        copyright: `Copyright © ${new Date().getFullYear()} Rimom Costa & Netanel Cohen Solal. Built with Docusaurus.`,
      },
      prism: {
        theme: prismThemes.github,
        darkTheme: prismThemes.dracula,
        additionalLanguages: ['python', 'bash', 'json'],
      },
    }),
};

export default config;
