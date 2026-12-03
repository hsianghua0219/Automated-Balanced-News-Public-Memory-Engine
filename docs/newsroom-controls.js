(() => {
  'use strict';
  const tools = document.querySelector('#home-reader-tools');
  if (!tools) return;

  const close = tools.querySelector('.reader-tools-close');
  close?.addEventListener('click', () => {
    tools.open = false;
    tools.querySelector('summary')?.focus();
  });

  // Keep the compact filter and result count out of the way while the expanded
  // reader controls occupy their row; restore both together on close.
  tools.addEventListener('toggle', () => {
    const row = tools.closest('.news-controls-row');
    row?.classList.toggle('reader-tools-expanded', tools.open);
  });
})();
