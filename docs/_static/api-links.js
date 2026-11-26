// Keep code links on the documented names only, and preview an API entry when hovering or focusing a link to it.
(function () {
  const LINKS = "article a.sphinx-codeautolink-a, article a.reference.internal[href*='#benchmax.']";

  // codeautolink also links variables to their types (`game` -> Game) and whole attribute chains (`env.step`).
  // Unwrap the parts that do not spell the documented name, so `load_game` and `step` stay linked.
  function trimCodeLinks() {
    document.querySelectorAll("a.sphinx-codeautolink-a").forEach((link) => {
      const target = decodeURIComponent(new URL(link.href).hash.slice(1)).replace(/^module-/, "");
      if (target !== "benchmax" && !target.startsWith("benchmax.")) {
        link.replaceWith(...link.childNodes);
        return;
      }
      const name = target.split(".").pop();
      const tokens = Array.from(link.childNodes);
      const match = tokens.findLastIndex((token) => token.textContent === name || token.textContent === target);
      if (match === -1) {
        link.replaceWith(...tokens);
        return;
      }

      // Highlighters keep a dotted module path as one token; link only its last part, as for attributes.
      const token = tokens[match];
      if (token.textContent === target && target !== name) {
        const prefix = token.cloneNode(false);
        prefix.textContent = target.slice(0, -name.length);
        token.textContent = name;
        tokens.splice(match, 0, prefix);
        link.before(...tokens.slice(0, match + 1));
        link.after(...tokens.slice(match + 2));
        return;
      }

      link.before(...tokens.slice(0, match));
      link.after(...tokens.slice(match + 1));
    });
  }

  function prepareLinks() {
    trimCodeLinks();
    // The preview replaces the browser's own tooltip, which Sphinx adds to cross-references.
    document.querySelectorAll(LINKS).forEach((link) => link.removeAttribute("title"));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", prepareLinks);
  } else {
    prepareLinks();
  }
  const pages = new Map();
  let popover;
  let timer;

  function loadPage(url) {
    if (!pages.has(url)) {
      pages.set(url, fetch(url)
        .then((response) => (response.ok ? response.text() : ""))
        .then((html) => new DOMParser().parseFromString(html, "text/html"))
        .catch(() => null));
    }
    return pages.get(url);
  }

  async function entryFor(link) {
    const url = new URL(link.href, window.location.href);
    const id = decodeURIComponent(url.hash.slice(1));
    if (!id) return null;

    const sameDocument = url.origin === window.location.origin && url.pathname === window.location.pathname;
    const page = sameDocument ? document : await loadPage(url.pathname);
    const signature = page && page.getElementById(id);
    if (signature && id.startsWith("module-")) return moduleEntry(id.slice("module-".length), signature);
    if (!signature || signature.tagName !== "DT") return null;

    const entry = document.createElement("div");
    const heading = signature.cloneNode(true);
    heading.removeAttribute("id");
    heading.querySelectorAll(".headerlink").forEach((anchor) => anchor.remove());
    heading.className = "api-preview-signature";
    entry.append(heading);

    const body = signature.nextElementSibling;
    const summary = body && Array.from(body.children)
      .find((child) => child.tagName === "P" && !child.textContent.startsWith("Bases:"));
    if (summary) entry.append(summary.cloneNode(true));
    return entry;
  }

  // A module target is the section holding the module docstring (or a marker before it); preview its first paragraph.
  function moduleEntry(name, marker) {
    let summary = marker.tagName === "SECTION" ? marker.querySelector(":scope > p") : marker.nextElementSibling;
    while (summary && summary.tagName !== "P") summary = summary.nextElementSibling;
    if (!summary) return null;

    const entry = document.createElement("div");
    const heading = document.createElement("div");
    heading.className = "api-preview-signature";
    heading.textContent = `module ${name}`;
    entry.append(heading, summary.cloneNode(true));
    return entry;
  }

  function place(link) {
    const bounds = link.getBoundingClientRect();
    const width = Math.min(popover.offsetWidth, window.innerWidth - 16);
    const left = Math.max(8, Math.min(bounds.left, window.innerWidth - width - 8));
    const below = bounds.bottom + 6;
    const top = below + popover.offsetHeight > window.innerHeight && bounds.top > popover.offsetHeight + 6
      ? bounds.top - popover.offsetHeight - 6
      : below;
    popover.style.left = `${left + window.scrollX}px`;
    popover.style.top = `${top + window.scrollY}px`;
  }

  async function show(link) {
    const entry = await entryFor(link);
    if (!entry || !link.matches(":hover, :focus-visible")) return;

    popover ??= Object.assign(document.createElement("div"), { className: "api-preview", role: "tooltip" });
    popover.replaceChildren(entry);
    document.body.append(popover);
    place(link);
  }

  function hide() {
    clearTimeout(timer);
    popover?.remove();
  }

  function schedule(event) {
    const link = event.target.closest(LINKS);
    if (!link) return;
    clearTimeout(timer);
    timer = setTimeout(() => show(link), 250);
  }

  document.addEventListener("mouseover", schedule);
  document.addEventListener("focusin", schedule);
  document.addEventListener("mouseout", (event) => {
    const link = event.target.closest(LINKS);
    if (link && !link.contains(event.relatedTarget)) hide();
  });
  document.addEventListener("focusout", hide);
  document.addEventListener("keydown", (event) => event.key === "Escape" && hide());
  window.addEventListener("scroll", hide, { passive: true });
})();
