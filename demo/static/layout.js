// Gradio can grow the embedded iframe to fit its contents. Size the studio from
// the Hub's actual viewport so that a resize doesn't feed back into the next one.
(() => {
  const root = document.documentElement;
  if (window.parent !== window) {
    let resizeTimer;
    const fit = ({clientHeight, offsetTop}) => {
      const height = Math.floor(clientHeight - Math.max(0, offsetTop)) - 1;
      if (height > 0 && root.style.getPropertyValue('--available') !== height + 'px') {
        root.style.setProperty('--available', height + 'px');
        root.style.setProperty('--embed-reserve', '56px');
        // iframe-resizer throttles size messages during rotation. Report the
        // settled height after Gradio has finished its own resize callbacks.
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => window.parentIFrame?.size(height), 120);
      }
    };
    function connect() {
      if (!window.parentIFrame?.getPageInfo) return;
      window.removeEventListener('message', connect);
      window.parentIFrame.autoResize(false);
      window.parentIFrame.getPageInfo(fit);
    }
    window.addEventListener('message', connect);
    connect();
    // ZeroGPU can replace iframe-resizer's single callback while a job runs.
    const prefix = '[iFrameSizer]pageInfo:';
    window.addEventListener('message', event => {
      if (event.source !== window.parent || typeof event.data !== 'string' ||
          !event.data.startsWith(prefix)) return;
      try { fit(JSON.parse(event.data.slice(prefix.length))); } catch {}
    });
  }

  // On very short screens, keep linked views together and retain their state.
  document.addEventListener('click', event => {
    const button = event.target.closest('#view-switch button');
    if (!button) return;
    for (const item of document.querySelectorAll('#view-switch button')) {
      item.setAttribute('aria-pressed', String(item === button));
    }
  });
})();
