// @ts-check

/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  tutorialSidebar: [
    'README',
    {
      type: 'category',
      label: 'Preparation',
      collapsible: true,
      collapsed: true,
      items: [
        'appendix-math-symbols-quick-reference',
      ],
    },
    {
      type: 'category',
      label: 'The Big Picture',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-00-what-are-transformers',
        'chapter-01-the-complete-pipeline',
      ],
    },
    {
      type: 'category',
      label: 'Input Preparation',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-02-building-our-vocabulary',
        'chapter-03-tokenization',
        'chapter-04-embeddings',
        'chapter-05-positional-encoding',
      ],
    },
    {
      type: 'category',
      label: 'The Transformer Block',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-06-multi-head-self-attention',
        'chapter-07-causal-masking',
        'chapter-08-feed-forward-network',
        'chapter-09-residual-connections-layer-normalization',
        'chapter-10-dropout',
      ],
    },
    {
      type: 'category',
      label: 'Building the Full Model',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-11-stacking-transformer-blocks',
        'chapter-12-output-head',
        'chapter-13-training-the-transformer',
        'chapter-14-inference',
      ],
    },
    {
      type: 'category',
      label: 'Advanced Topics',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-15-all-the-hyperparameters',
        'chapter-16-common-training-problems-solutions',
        'chapter-17-additional-techniques',
        'chapter-18-putting-it-all-together',
      ],
    },
    {
      type: 'category',
      label: 'Real-World Applications',
      collapsible: true,
      collapsed: true,
      items: [
        'chapter-19-from-language-model-to-chatgpt',
        'chapter-20-three-transformer-architectures',
        'chapter-21-quick-quizzes',
        'chapter-22-going-further',
      ],
    },
  ],
};

export default sidebars;
